# Requirement 4: Modifications and Improvements

This document describes the three modifications applied to the baseline algorithms (ResNet18 and MobileNetV2) and provides clear reasoning for each.

---

## Overview

| Modification | Applied To | Baseline? | Modified? |
|---|---|---|---|
| Class-Balanced Loss | Both models | ❌ Plain CE | ✅ Weighted CE |
| Label Smoothing (ε=0.1) | Both models | ❌ Hard labels | ✅ Soft labels |
| Partial Backbone Fine-Tuning | Both models | ❌ Fully frozen | ✅ Last block unfrozen |

---

## Modification 1: Class-Balanced Cross-Entropy Loss

### What it is
In the **baseline**, the loss function is standard cross-entropy loss with equal weight per sample regardless of class frequency:

$$\mathcal{L}_{CE} = -\sum_{c=1}^{7} y_c \log(\hat{y}_c)$$

In the **modified** version, each class is assigned an inverse-frequency weight $w_c$:

$$w_c = \frac{1}{n_c}, \quad \text{normalized so that } \bar{w} = 1$$

$$\mathcal{L}_{weighted} = -\sum_{c=1}^{7} w_c \cdot y_c \log(\hat{y}_c)$$

### Why it is needed

FER-2013 has severe class imbalance. The "disgust" class has only **547 samples** vs. "happy" with **8,990**. Without balancing:
- The model is exposed to "happy" ~16× more than "disgust" per epoch.
- The gradient updates are dominated by majority classes.
- The model learns to predict "happy" and "neutral" correctly while failing on minority classes (disgust, fear, surprise).

Inverse-frequency weighting ensures that the gradient contribution of each class is approximately equalized across the training set.

### Evidence of benefit
Minority-class recall (especially disgust, fear) is expected to improve significantly. Confusion matrices from the experiment section show this effect.

> **Reference**: Cui, Y., et al. (2019). *Class-balanced loss based on effective number of samples.* CVPR 2019.

---

## Modification 2: Label Smoothing (ε = 0.1)

### What it is
In the **baseline**, training uses hard one-hot labels: the target for the ground-truth class is 1.0 and all others are 0.0.

In the **modified** version, label smoothing replaces this with soft targets:

$$\tilde{y}_c = \begin{cases} 1 - \varepsilon + \frac{\varepsilon}{K} & \text{if } c = \text{true class} \\ \frac{\varepsilon}{K} & \text{otherwise} \end{cases}$$

With ε = 0.1 and K = 7:
- True class target: 1 − 0.1 + 0.1/7 ≈ **0.914**
- Other classes: 0.1/7 ≈ **0.014**

### Why it is needed

FER-2013 contains **noisy and ambiguous labels** (crowd-sourced annotations from Google Image Search). Inter-annotator agreement is estimated at ~65%. When training on noisy labels with hard targets, the model tends to:
- Overfit to mislabeled samples.
- Produce overconfident softmax outputs, which do not reflect the true ambiguity.

Label smoothing acts as a **regularizer** that:
1. Prevents overconfidence (logits from growing unboundedly large).
2. Reduces overfitting to label noise.
3. Improves calibration of the probability outputs.

> **Reference**: Szegedy, C., et al. (2016). *Rethinking the inception architecture for computer vision.* CVPR 2016.

---

## Modification 3: Partial Backbone Fine-Tuning

### What it is

In the **baseline**, the entire pre-trained backbone is frozen — only the new classification head (FC layer) is trained.

In the **modified** version, the **last residual/convolutional block** of the backbone is also unfrozen and trained end-to-end with the head:
- **ResNet18**: `layer4` (2× residual blocks, 512 channels) is unfrozen.
- **MobileNetV2**: `features[-1]` (last inverted residual block) is unfrozen.

```
Frozen Layers     | Trainable Layers
──────────────────┼──────────────────────────────────
Conv1, Layer1,    | Layer4 (ResNet18)
Layer2, Layer3    | or features[-1] (MobileNetV2)
                  | + Classification Head (both)
```

### Why it is needed

ImageNet and FER-2013 are very different domains:
- **ImageNet**: high-resolution (224×224+), diverse objects, textures, scenes.
- **FER-2013**: low-resolution (48×48, upscaled to 224), grayscale-like, face-only images.

The early layers of a pre-trained network capture universal features (edges, textures) that transfer well. However, the **later layers** capture task-specific, high-level features (object parts, semantic attributes) that are specifically tuned for ImageNet categories — and may not be optimal for facial expression discrimination.

Allowing the last block to adapt its representations to the FER domain improves the model's ability to detect subtle emotion-specific facial action units (e.g., lip curvature for happiness, brow furrowing for anger).

**Trade-off**: More parameters are trained → risk of overfitting without the regularization from Modifications 1 and 2. This is why all three modifications work together synergistically.

---

## How the Modifications Work Together

```
FER-2013 Challenge          →    Modification Applied
──────────────────────────────────────────────────────
Class imbalance             →    Mod 1: Class-Balanced Loss
Noisy/ambiguous labels      →    Mod 2: Label Smoothing
Domain gap (ImageNet→FER)   →    Mod 3: Partial Fine-Tuning
```

The three modifications are complementary:
- Mod 3 (fine-tuning) increases model capacity for the new domain.
- Mod 1 (class balancing) ensures all classes contribute to the gradient equally.
- Mod 2 (label smoothing) prevents over-adaptation to noisy labels during fine-tuning.
