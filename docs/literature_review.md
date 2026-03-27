# Requirement 2: Literature Review

This section surveys the key algorithms and methods relevant to the Islamic Emotion Recognition project, covering face detection, deep learning architectures for classification, the benchmark dataset, and training improvements.

---

## 1. Face Detection — Viola-Jones Haar Cascade

**Algorithm**: Integral image-based sliding-window classifier using Haar-like features, AdaBoost feature selection, and a cascade of classifiers.

**Description**: Viola & Jones (2001) proposed a real-time face detection framework that becomes the foundation for OpenCV's `haarcascade_frontalface_default.xml`. The cascade structure allows rapid rejection of non-face windows, enabling near-real-time performance on CPUs. In this project, Haar Cascade is used in `face_preprocessing.py` to locate the face region before passing it to the deep learning classifier.

**Limitation**: Sensitive to non-frontal poses and requires frontal face alignment.

> **Reference**: Viola, P., & Jones, M. (2001). *Rapid object detection using a boosted cascade of simple features.* Proceedings of CVPR 2001. IEEE.

---

## 2. ResNet — Deep Residual Learning

**Algorithm**: Convolutional Neural Network with residual (skip) connections that allow training of very deep networks by bypassing vanishing-gradient problems.

**Description**: He et al. (2016) introduced the residual block: $F(x) + x$, where $F(x)$ is the learned residual and $x$ is the identity shortcut. This allowed training of networks up to 152 layers deep. **ResNet18** (18-layer variant) is the baseline model in this project, pre-trained on ImageNet and fine-tuned for 7-class emotion recognition.

> **Reference**: He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep residual learning for image recognition.* Proceedings of CVPR 2016. IEEE.

---

## 3. MobileNetV2 — Efficient Mobile Architecture

**Algorithm**: CNN using depthwise separable convolutions and inverted residual blocks with linear bottlenecks.

**Description**: Sandler et al. (2018) designed MobileNetV2 for resource-constrained environments (mobile, embedded). Key ideas: (i) depthwise separable convolutions reduce computation by ~8–9× vs. standard convolutions; (ii) inverted residuals expand features to high dimension for non-linear interaction then project back; (iii) linear bottleneck preserves information. In this project, MobileNetV2 is the second (modified) algorithm, suitable for real-time webcam inference.

> **Reference**: Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted residuals and linear bottlenecks.* Proceedings of CVPR 2018.

---

## 4. Transfer Learning for Facial Expression Recognition

**Description**: Rather than training CNNs from scratch on small FER datasets, transfer learning leverages weights pre-trained on large-scale datasets (ImageNet, ~1.2M images). Mollahosseini et al. (2016) demonstrated that fine-tuning deep CNNs pre-trained on ImageNet achieves competitive FER accuracy even with limited labeled data. This is the core strategy of both algorithms in this project.

> **Reference**: Mollahosseini, A., Chan, D., & Mahoor, M. H. (2016). *Going deeper in facial expression recognition using deep neural networks.* Proceedings of WACV 2016. IEEE.

---

## 5. FER-2013 Dataset

**Description**: The Facial Expression Recognition 2013 (FER-2013) dataset was introduced at the ICML 2013 Challenges in Representation Learning workshop. It contains 35,887 grayscale 48×48 face images labeled across 7 emotions, split into Training (28,709), PublicTest (3,589), and PrivateTest (3,589) sets. Despite its widespread use, the dataset is known for noisy labels and class imbalance (disgust: 547 samples vs. happy: 8,990).

> **Reference**: Goodfellow, I. J., Erhan, D., Carrier, P. L., Courville, A., Mirza, M., Hamner, B., ... & Bengio, Y. (2013). *Challenges in representation learning: A report on three machine learning contests.* ICML 2013 Workshop.

---

## 6. Class-Balanced Loss

**Description**: To handle class imbalance, Cui et al. (2019) propose weighting the loss function by the effective number of samples per class: $w_c = \frac{1-\beta}{1-\beta^{n_c}}$. In this project, a simpler inverse-frequency weighting is used: $w_c = 1/n_c$, normalized across classes. This up-weights the loss contributed by rare classes (e.g., disgust) and improves minority-class recall.

> **Reference**: Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019). *Class-balanced loss based on effective number of samples.* Proceedings of CVPR 2019.

---

## 7. Label Smoothing

**Description**: Szegedy et al. (2016) introduced label smoothing as a regularization technique: the hard one-hot target $y=1$ is replaced by $(1-\varepsilon) + \varepsilon/K$, where $\varepsilon$ is the smoothing factor (0.1 in this project) and $K$ is the number of classes. This prevents the model from becoming overconfident, which is especially important when training labels are noisy (as in FER-2013).

> **Reference**: Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). *Rethinking the inception architecture for computer vision.* Proceedings of CVPR 2016.

---

## Summary Table

| Algorithm / Method | Used In | Key Reference |
|---|---|---|
| Haar Cascade (Viola-Jones) | Face detection | Viola & Jones, CVPR 2001 |
| ResNet18 | Algorithm 1 (baseline + modified) | He et al., CVPR 2016 |
| MobileNetV2 | Algorithm 2 (baseline + modified) | Sandler et al., CVPR 2018 |
| Transfer Learning | Both algorithms | Mollahosseini et al., WACV 2016 |
| FER-2013 Dataset | Training data | Goodfellow et al., ICML 2013 |
| Class-Balanced Loss | Modification | Cui et al., CVPR 2019 |
| Label Smoothing | Modification | Szegedy et al., CVPR 2016 |
