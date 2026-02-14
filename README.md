# Eera ML Project

Eera transforms a standard smartphone camera into a real-time mobility assistant for the visually impaired, using highly optimized deep learning models for object/hazard detection and depth estimation.

## 🚀 Active Model: YOLO11n (COCO Pre-trained)
For the MVP/App Integration, we use the **Ultralytics YOLO11n** model pre-trained on the **MS COCO dataset**.

- **Model File**: `models/export/yolo11n.onnx` (10.2 MB)
- **Format**: ONNX (Open Neural Network Exchange) — compatible with Android/iOS.
- **Capabilities**: Detects **80 classes** of common objects including:
    - **Person, Car, Bicycle, Motorcycle, Bus, Truck, Traffic Light** (Crucial for outdoor navigation)
    - **Chair, Couch, Potted Plant, Bed, TV** (Indoor navigation)
- **Performance**: High accuracy with extremely low latency suitable for real-time mobile inference.

## Pipeline Overview
1. **Model Selection:**
	- **YOLO11n**: Selected for its superior balance of speed and accuracy compared to YOLOv8/v10.
2. **Training & Verification:**
	- A fine-tuning demo was executed on `coco128` to verify the training pipeline (see `notebooks/train_yolo.ipynb`).
	- **Final export uses the pristine pre-trained weights** to ensure maximum generalizability.
3. **Export & Quantization:**
	- **ONNX**: Exported with `opset=17` and simplification on.
	- **TFLite**: Available via conversion (requires `onnx2tf`).
4. **Deployment:**
	- Integrate `yolo11n.onnx` into the mobile app (using `onnxruntime` or similar).

## Usage
1. Install dependencies:
	```sh
	pip install -r requirements.txt
	```
2. Run the training notebook in `notebooks/train_yolo.ipynb` to reproduce the demo and re-export models.
3. Exported models will be saved in `notebooks/`.

## Datasets
- **MS COCO**: General objects (80 classes). Used for pre-training.
- **COCO128**: Small subset used for pipeline verification/demo.
- **Custom**: Future expansion for specific hazards (potholes, drop-offs).

## Notes
- To re-export the model, run the "Export" cell in the notebook.
- For TFLite support, ensure `tensorflow` and `onnx2tf` are installed.

---
For more details, see the notebook and configs.
