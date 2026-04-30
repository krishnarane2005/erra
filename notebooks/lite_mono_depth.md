# Lite-Mono Depth Estimation — Eera Project

## What is this notebook?

`lite_mono_depth.ipynb` runs monocular depth estimation using the [Lite-Mono](https://github.com/noahzn/Lite-Mono) model on Google Colab. It is part of the Eera assistive vision system and demonstrates how a single RGB camera frame can be turned into a depth map, which is then used to estimate how close detected objects are.

---

## Why depth estimation in Eera?

Eera uses two AI models in parallel:

1. **YOLO** — detects objects (people, poles, cars, stairs) and returns bounding boxes
2. **Lite-Mono** — estimates depth from a single camera frame (no LiDAR needed)

The depth map is fused with YOLO bounding boxes to compute a **proximity score** per detected object. This score drives the voice alert — e.g. *"Pole ahead, very close. Stop or move around."*

> Note: Monocular depth is scale-ambiguous. The output is **relative** depth, not absolute metric distance. Calibration is needed to map scores to real-world meters.

---

## Requirements

- Google Colab with T4 GPU (free tier works)
- `encoder.pth` and `depth.pth` weight files (see Cell 4 for download link)
- Python packages: `timm==0.6.13`, `pytorch-linear-warmup-cosine-annealing-warm-restarts-weight-decay`, `opencv-python`, `matplotlib`, `Pillow`

All packages are installed automatically by the notebook.

---

## How to run

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Click `File → Upload notebook` and upload `lite_mono_depth.ipynb`
3. Set runtime: `Runtime → Change runtime type → T4 GPU → Save`
4. Run cells top to bottom

---

## Cell-by-Cell Guide

### Cell 1 — Check GPU
Verifies CUDA is available. If no GPU is detected, the notebook will still run on CPU but much slower.

### Cell 2 — Clone Repo
Clones the official [Lite-Mono GitHub repo](https://github.com/noahzn/Lite-Mono) into `/content/Lite-Mono`. Skips if already cloned (safe to re-run).

### Cell 3 — Install Dependencies
Installs:
- `timm==0.6.13` — vision transformer backbone used by Lite-Mono encoder
- `pytorch-linear-warmup-cosine-annealing-warm-restarts-weight-decay` — scheduler used during training
- `opencv-python`, `matplotlib`, `Pillow` — image handling and visualization

### Cell 4 — Upload Weights
Downloads pretrained weights from SurfDrive and uploads them to Colab.

**Steps before running:**
1. Open: https://surfdrive.surf.nl/files/index.php/s/CUjiK221EFLyXDY
2. Download and extract the zip
3. Make sure you have the **lite-mono** variant (not `lite-mono-8m` or `lite-mono-small`)
4. Run the cell and upload both `encoder.pth` and `depth.pth`

The cell checks if valid weights already exist and skips the upload if so.

**Expected file sizes:**
- `encoder.pth` — ~30 MB
- `depth.pth` — ~0.9 MB

### Cell 5 — Download Test Image
Downloads a street scene image from the web to use as a test input. Displays it in the notebook.

### Cell 6 — Load Model
Loads the Lite-Mono encoder and decoder from the uploaded weights.

Key details:
- Uses `from networks import LiteMono, DepthDecoder` (explicit import to avoid package conflicts)
- `strict=False` on the decoder load — ignores metadata keys (`total_ops`, `total_params`) that are sometimes saved in the checkpoint
- Decoder uses `scales=range(3)` matching the pretrained checkpoint

### Cell 7 — Inference Function (`run_depth`)
Defines the main inference function.

```python
disp_norm = run_depth(image_path, feed_width=640, feed_height=192)
```

**What it does:**
1. Loads and resizes the image to 640×192 (KITTI training resolution)
2. Runs encoder → decoder to get a disparity map
3. Resizes the disparity map back to the original image resolution
4. Normalizes to `[0, 1]` — higher value = closer to camera
5. Saves a side-by-side visualization PNG

**Returns:** `disp_norm` — a `(H, W)` float32 numpy array

### Cell 8 — Run on Test Image
Runs `run_depth` on the downloaded test image. Stores result in `disp_map` for use in Cell 10.

### Cell 9 — Upload Your Own Image
Upload any outdoor JPG/PNG. Runs depth estimation on it and updates `disp_map`. Safe to skip — Cell 10 falls back to the test image.

### Cell 10 — Bounding Box Depth Scoring (`get_box_depth`)
Simulates the Eera fusion layer. Given a YOLO bounding box, samples the depth map inside it and returns a proximity score and risk level.

```python
score, risk = get_box_depth(disp_map, (x1, y1, x2, y2))
```

**Risk thresholds:**

| Score range | Risk level |
|-------------|------------|
| > 0.65      | HIGH       |
| 0.35 – 0.65 | MEDIUM     |
| < 0.35      | LOW        |

The cell also renders the depth map with colored bounding boxes overlaid and saves it to `/content/depth_with_boxes.png`.

### Cell 11 — Voice Alert Generation (`generate_alert`)
Converts a risk level into the spoken alert string Eera would output via Android TTS.

```python
alert = generate_alert(label, score, risk)
# e.g. 'Warning! Pole very close ahead. Stop or move around.'
```

---

## Output Files

| File | Description |
|------|-------------|
| `/content/test_image_depth_result.png` | Side-by-side: original + depth map |
| `/content/depth_with_boxes.png` | Depth map with YOLO box overlays and risk scores |

---

## Integration Notes (for Eera Android app)

- The model needs to be exported to TFLite or ONNX for on-device inference (see `src/deployment/export_edge_models.py`)
- The `get_box_depth` logic maps directly to the fusion layer in the Android pipeline
- Risk thresholds (0.65 / 0.35) may need tuning based on real-world testing at pedestrian camera height
- The model was trained on KITTI (car-mounted camera). Fine-tuning on walking-height footage will improve accuracy for Eera's use case

---

## Known Limitations

- Depth is **relative**, not metric — "HIGH" means closer than "LOW", not a specific distance in meters
- Model trained on KITTI (driving dataset) — performance at walking height may vary
- Low light, glare, and motion blur degrade depth quality
