# Lite-Mono: Model Overview for Eera Project

> Reference paper: "Lite-Mono: A Lightweight CNN and Transformer Architecture for Self-Supervised Monocular Depth Estimation"
> Authors: Ning Zhang et al. | arXiv: 2211.13202 | Published: Nov 2022, revised Mar 2023

---

## 1. What Problem Does It Solve?

Most phones don't have a depth sensor (LiDAR or structured light). Eera needs to know **how far away** a detected object is — but only has a standard RGB camera.

Lite-Mono solves this: given a **single RGB image**, it outputs a **dense depth map** — a per-pixel estimate of relative distance. No stereo camera, no LiDAR, no special hardware needed.

---

## 2. What is "Self-Supervised"?

This is one of the most important things to understand about Lite-Mono.

Traditional depth models need **ground-truth depth labels** (e.g., from LiDAR scans) to train. That data is expensive and hard to collect.

Lite-Mono is **self-supervised** — it learns depth from **consecutive video frames** without any depth labels. The key idea:

> If you know how the camera moved between two frames, you can reconstruct what the second frame should look like from the first. If your depth estimate is correct, the reconstruction will be accurate. The model trains by minimizing the reconstruction error.

This is called **photometric reprojection loss**. It means you can train on any video footage — no LiDAR required.

---

## 3. Architecture Overview

Lite-Mono has two networks:

### 3.1 DepthNet (Encoder + Decoder)
Takes a single image → outputs a depth map.

**Encoder** — hybrid CNN + Transformer:
- Uses a lightweight CNN backbone to extract local features at multiple scales
- Two key modules are stacked in the encoder:

  **CDC (Consecutive Dilated Convolutions)**
  - A series of convolutions with increasing dilation rates (e.g., 1, 2, 4)
  - Dilation means the convolution kernel "skips" pixels, expanding its receptive field without adding parameters
  - This captures multi-scale local texture and edge information efficiently
  - Think of it as: one layer that can see fine details AND broader context simultaneously

  **LGFI (Local-Global Features Interaction)**
  - A lightweight self-attention module (Transformer-style)
  - After CDC extracts local features, LGFI mixes them with global context
  - Self-attention lets every pixel "look at" every other pixel to understand scene-level structure
  - This is what helps the model understand that a distant road surface is far, not just a flat texture

**Decoder** — standard multi-scale upsampling:
- Takes encoder features at 4 scales
- Progressively upsamples back to full resolution
- Outputs disparity maps at each scale (finest = `("disp", 0)`)

### 3.2 PoseNet
- Takes two consecutive frames as input
- Predicts the **relative camera pose** (rotation + translation) between them
- Used only during training for the photometric loss
- Not needed at inference time (we only use DepthNet)

---

## 4. Disparity vs Depth

The model outputs **disparity**, not depth directly.

- Disparity = inverse of depth: `depth = 1 / disparity`
- Closer objects → higher disparity value
- Further objects → lower disparity value

In the notebook, we normalize disparity to `[0, 1]`:
- `1.0` = closest point in the scene
- `0.0` = furthest point in the scene

This is why in the depth map visualization, **bright = close, dark = far**.

---

## 5. Scale Ambiguity — The Key Limitation

Monocular depth is **scale-ambiguous**. This is fundamental and important to understand.

When training on video without ground-truth depth, the model learns the *shape* of the scene but not the *absolute scale*. A scene could be 2 meters wide or 20 meters wide — the photometric loss looks the same.

**What this means for Eera:**
- The raw disparity values are relative, not metric (not in meters)
- A score of `0.8` means "closer than 0.5" — it does NOT mean "0.8 meters away"
- To get real-world distances, you need a **scale factor** calibrated against a known reference

**How Eera handles this:**
- We use the normalized disparity as a **proximity score** (0–1)
- We define risk thresholds (HIGH > 0.65, MEDIUM > 0.35) based on relative closeness
- This is sufficient for alert generation without needing metric depth

---

## 6. Why Lite-Mono for Eera?

| Property | Why it matters for Eera |
|---|---|
| Lightweight (~3M params) | Runs on mobile hardware (TFLite/ONNX export) |
| Self-supervised | No LiDAR training data needed |
| Single RGB input | Works with any standard phone camera |
| Hybrid CNN+Transformer | Good balance of local detail and global scene understanding |
| Outperforms Monodepth2 | Better accuracy with ~80% fewer parameters than comparable models |

---

## 7. Model Variants

The Lite-Mono repo provides three sizes:

| Variant | Parameters | Notes |
|---|---|---|
| `lite-mono` | ~3M | Default — used in Eera |
| `lite-mono-small` | ~2M | Faster, slightly less accurate |
| `lite-mono-8m` | ~8M | More accurate, heavier |

We use `lite-mono` (the default) as the best balance for mobile deployment.

---

## 8. Training Dataset — KITTI

The pretrained weights were trained on the **KITTI dataset**:
- Outdoor driving footage from a car-mounted camera
- Camera height: ~1.65m (car roof)
- Scenes: roads, buildings, pedestrians, vehicles

**Implication for Eera:** The model was trained at driving height, but Eera uses a phone held at walking height (~1.2–1.5m). This means:
- The model still works well for outdoor scenes
- Fine-tuning on pedestrian-height footage would improve accuracy
- Ground-level hazards (steps, potholes) may be less reliable than mid-scene objects

---

## 9. Input / Output Specification

| Property | Value |
|---|---|
| Input size | 640 × 192 (width × height) |
| Input format | RGB image, normalized to [0, 1] |
| Output | Disparity map, same resolution as input |
| Output range | Raw sigmoid output, normalized to [0, 1] in post-processing |
| Inference device | GPU (T4 on Colab) or CPU |

---

## 10. How It Fits Into Eera's Pipeline

```
Camera Frame (RGB)
        │
        ▼
  Lite-Mono Encoder
  (CDC + LGFI layers)
        │
        ▼
  Lite-Mono Decoder
  (multi-scale upsampling)
        │
        ▼
  Disparity Map (H × W)
        │
        ▼
  Fusion Layer
  (sample depth at each YOLO bounding box)
        │
        ▼
  Proximity Score per Object
        │
        ▼
  Risk Classification (HIGH / MEDIUM / LOW)
        │
        ▼
  Voice Alert via Android TTS
  e.g. "Warning! Pole very close ahead."
```

---

## 11. Key Metrics (KITTI Eigen Split)

Standard depth estimation metrics — lower is better for error metrics, higher is better for accuracy:

| Metric | What it measures | Lite-Mono result |
|---|---|---|
| AbsRel | Mean absolute relative error | ~0.107 |
| SqRel | Mean squared relative error | ~0.765 |
| RMSE | Root mean squared error (meters) | ~4.561 |
| δ < 1.25 | % pixels within 25% of ground truth | ~0.876 |

These are competitive with much larger models while using ~80% fewer parameters than Monodepth2.

> Source: arXiv 2211.13202

---

## 12. Likely Evaluator Questions

**Q: Why not use a stereo camera or LiDAR for depth?**
A: Most Android phones don't have stereo cameras or LiDAR. Eera is designed to work on standard hardware. Monocular depth is the only viable option for broad device compatibility.

**Q: How accurate is the depth estimation?**
A: The depth is relative, not metric. It reliably distinguishes close vs. far objects in outdoor scenes. For Eera's use case (alert generation), relative proximity is sufficient — we don't need exact meter values.

**Q: Why does the model output disparity instead of depth?**
A: Disparity is numerically more stable to predict. Near objects have large disparity values (easy to distinguish), while far objects have small values. Predicting depth directly would compress the near-object range and make training harder.

**Q: What is the CDC module?**
A: Consecutive Dilated Convolutions — a stack of convolutions with increasing dilation rates. This lets the model capture features at multiple scales (fine texture AND broad structure) without increasing the number of parameters.

**Q: What is the LGFI module?**
A: Local-Global Features Interaction — a lightweight self-attention block. After CDC extracts local features, LGFI uses attention to mix in global scene context. This helps the model understand depth relationships across the whole image, not just locally.

**Q: Why was KITTI used for training and not a pedestrian dataset?**
A: KITTI is the standard benchmark for outdoor depth estimation and has the most available pretrained weights. For a production version of Eera, fine-tuning on pedestrian-height footage would improve accuracy, especially for ground-level hazards.

**Q: How would you deploy this on Android?**
A: Export the model to TFLite or ONNX format (see `src/deployment/export_edge_models.py`), then run inference using TensorFlow Lite or ONNX Runtime Mobile. Quantization (INT8) can further reduce model size and improve inference speed on mobile.

**Q: What are the limitations?**
A: Performance degrades in low light, heavy rain, glare, motion blur, and very crowded scenes. The model was trained on driving footage, so pedestrian-height scenes may have reduced accuracy. Depth is relative, not metric.