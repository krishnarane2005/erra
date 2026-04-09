# Eera (Effective Eye Replication Agent) - Object Detection Model

## Project Overview
The **Eera** project aims to provide real-time object detection for blind and visually impaired users. By leveraging a customized YOLO11-Nano architecture, the system identifies critical environmental elements (obstacles, cars, people) to ensure user safety and navigation assistance. 

## Mathematical Model & Evaluation Metrics

To rigorously assess the performance of the model, we utilize the **Intersection over Union (IoU)** metric combined with class-matching to assign detections as True Positives (TP), False Positives (FP), or False Negatives (FN).

### 1. Intersection over Union (IoU)
The IoU threshold determines if a predicted bounding box sufficiently overlaps with the ground truth box:

$$IoU = \frac{\text{Area of Overlap}}{\text{Area of Union}}$$

*If $IoU \ge 0.45$ and the predicted class matches the ground truth, it is counted as a successful detection.*

### 2. Classification Metrics
Based on the IoU logic, we calculate the primary health metrics for the model:

* **True Positives (TP):** The model correctly detected and classified an object.
* **False Positives (FP):** The model detected an object where there was none, or misclassified it (False Alarm).
* **False Negatives (FN):** The model completely missed a ground-truth object (Missed Object).

We then compute:

**Precision:** Out of all detections made, what fraction was correct?
$$\text{Precision} = \frac{TP}{TP + FP}$$

**Recall:** Out of all actual objects in the scene, what fraction did we successfully detect? *(Critical for Eera user safety)*
$$\text{Recall} = \frac{TP}{TP + FN}$$

**F1 Score:** The harmonic mean of Precision and Recall.
$$\text{F1 Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

---

## Evaluation Results

Based on our validation dataset evaluations, the model yielded the following object-level detection results:

| Metric | Value | Description |
| :--- | :--- | :--- |
| **True Positives (TP)** | 245 | Correct hits |
| **False Positives (FP)** | 148 | False alarms |
| **False Negatives (FN)** | 177 | Missed objects |
| **Precision** | 0.6234 | 62.3% of predictions are correct |
| **Recall** | 0.5806 | 58.0% of actual objects are found |
| **F1 Score** | 0.6012 | Overall balance |

---

## Visualizations

### 1. Error Analysis Bar Chart
This chart visualizes the distribution of accurate hits, false alarms, and missed objects.
*(Graphs are automatically saved during the pipeline run in the `runs/` directory).*

![Error Analysis](notebooks/runs/detect/val/error_analysis_barplot.png "Error Analysis Bar Plot")
*(Note: Replace relative path if your actual run plot is saved elsewhere, e.g., using output from seabron directly)*

### 2. Confusion Matrix
The confusion matrix highlights exactly which classes the model struggles with or confuses for one another.

![Confusion Matrix](notebooks/runs/detect/val/confusion_matrix_normalized.png "Normalized Confusion Matrix")

### 3. F1-Confidence Curve
This curve illustrates how the F1 score peaks across different confidence thresholds.

![F1 Curve](notebooks/runs/detect/val/BoxF1_curve.png "F1 Score Curve")

---

## Deployment & Mobile Readiness
The model is ultimately quantized to **INT8** and exported to **TFLite/ONNX** formats to run natively on mobile NPUs (Snapdragon / MediaTek) to ensure real-time latency ($\ge 15$ FPS target) critical for blind-user navigation.