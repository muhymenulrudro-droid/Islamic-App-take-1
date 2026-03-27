# Requirement 1: Problem Definition

## Problem Statement

**Facial Emotion Recognition (FER)** is the task of automatically identifying a human's emotional state from a facial image. Given an input image $I$ containing at least one human face, the goal is to produce a label $\hat{y} \in \{\text{angry, disgust, fear, happy, sad, surprise, neutral}\}$ — a 7-class classification problem.

In this project, FER is used as the backbone of an **Islamic Emotion-Aware Reminder System**: a real-time application that detects the user's emotion via webcam and surfaces a contextually appropriate Hadith or Quranic verse.

---

## Why is FER Hard?

Facial Emotion Recognition is considered a **challenging open problem** in computer vision due to the following factors:

### 1. High Intra-Class Variance
The same emotion (e.g., "happy") can appear dramatically different across individuals due to:
- Age, skin tone, facial structure
- Cultural differences in expression
- Degrees of intensity (mild smile vs. broad laugh)

### 2. High Inter-Class Similarity
Emotions share overlapping facial action units (e.g., "fear" and "surprise" both produce raised eyebrows and open mouths), making boundary cases hard to classify.

### 3. Pose, Illumination, and Occlusion (PIO)
Real-world conditions include:
- Off-frontal head poses (profile, tilted)
- Varying lighting (shadowing, harsh backlight)
- Occlusions (glasses, hair, masks)

### 4. Label Noise
FER-2013 (the benchmark dataset used here) was assembled via crowd-sourcing on Google Image Search. It is known to contain **noisy, inconsistent annotations** — inter-rater agreement is estimated at only ~65% for some emotion categories [Goodfellow et al., 2013].

### 5. Class Imbalance
The FER-2013 training set is highly imbalanced:

| Emotion  | Training samples |
|----------|-----------------|
| Happy    | ~8,990          |
| Neutral  | ~6,198          |
| Sad      | ~6,077          |
| Fear     | ~5,121          |
| Angry    | ~4,953          |
| Surprise | ~4,002          |
| **Disgust** | **547**      |

This skew causes naïve classifiers to collapse toward majority classes.

### 6. Computational Complexity

FER must run **in real time** on consumer hardware. A model that achieves high accuracy with GPU-scale compute is impractical for embedded or webcam applications. This motivates the use of lightweight architectures (e.g., MobileNetV2) and transfer learning.

---

## Problem Complexity Class

From a machine learning perspective:
- **Input space**: Images of size 48×48 pixels (FER-2013 native), giving 2,304-dimensional input per channel.
- **Output space**: 7 discrete classes.
- **Training complexity**: O(N · E · T) where N = dataset size, E = epochs, T = per-sample forward+backward cost for the chosen architecture.
- **Inference complexity**: O(T_inf) — must be < 33ms/frame for 30 FPS real-time performance.

Both ResNet18 and MobileNetV2 are polynomial-time algorithms, but their practical speed-accuracy trade-offs differ significantly (see Algorithm Explanation).

---

## References

- Goodfellow, I. J., et al. (2013). *Challenges in representation learning: A report on three machine learning contests.* Neural Networks, 64, 59–63.
- Ekman, P. (1992). *An argument for basic emotions.* Cognition & Emotion, 6(3–4), 169–200.
- Li, S., & Deng, W. (2020). *Deep facial expression recognition: A survey.* IEEE Transactions on Affective Computing.
