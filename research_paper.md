# Eera: Real-Time Assistive Vision for the Visually Impaired using Optimized Deep Learning Models

**Abstract**
Mobility remains one of the most significant challenges for individuals with visual impairments. Traditional aids, such as white canes and guide dogs, provide critical support but lack the ability to offer detailed environmental awareness at distance. This paper presents **Eera** (Effective Eye Replication Agent), a mobile-first assistive vision system designed to provide real-time object detection and distance estimation using a standard smartphone camera. We propose a dual-stream architecture that combines a high-speed **YOLO11-Nano** object detector with a lightweight **Lite-Mono** monocular depth estimation network. By optimizing these models for on-device inference via ONNX and TFLite, Eera achieves real-time performance on commodity mobile hardware. Our system integrates these streams through a proximity-aware fusion layer that generates context-specific voice alerts, significantly enhancing the situational awareness and safety of visually impaired users during outdoor navigation.

---

## 1. Introduction
The World Health Organization estimates that approximately 2.2 billion people globally have a near or far vision impairment. For this population, navigating complex outdoor environments—characterized by vehicular traffic, pedestrian movement, and stationary obstacles—poses substantial safety risks. While assistive technologies have advanced, high-performance systems often require specialized hardware (e.g., LiDAR or stereo cameras) that is expensive and inaccessible to many.

Smartphone ubiquity offers a unique opportunity to deploy sophisticated computer vision solutions. However, real-time processing on mobile devices presents a dual challenge: maintaining high accuracy for safety-critical detection while operating within strict power and latency constraints. 

**Eera** addresses these challenges by leveraging state-of-the-art deep learning architectures optimized for "edge" deployment. The system focuses on **micro-navigation**, identifying immediate hazards and providing relative distance feedback. Unlike existing solutions that rely solely on object detection, Eera incorporates monocular depth estimation to distinguish between distant objects and immediate collision risks, providing a more nuanced understanding of the environment.

---

## 2. Proposed Methodology

### 2.1 System Architecture
The Eera pipeline operates as a real-time, dual-stream processing loop. Each frame captured from the device's camera is normalized and fed into two independent neural networks:
1. **Detection Stream**: Identifies object classes and provides 2D bounding boxes.
2. **Depth Stream**: Generates a dense, per-pixel relative depth map.

The outputs are synchronized in a **Fusion Layer**, which samples the depth map within the detected bounding boxes to calculate a **Proximity Score**. This score is then processed through a risk-assessment engine that generates prioritized voice alerts through the Android Text-to-Speech (TTS) engine.

### 2.2 Object Detection: YOLO11-Nano
For obstacle identification, we utilize **YOLO11n**, the latest evolution in the You Only Look Once family. We selected the "Nano" variant for its exceptional balance of mAP (mean Average Precision) and inference speed.
- **Pre-training**: The model is pre-trained on the **MS COCO** dataset, enabling the detection of 80 common object classes including vehicles, pedestrians, traffic lights, and indoor furniture.
- **Optimization**: The model is exported to the **ONNX** format with `opset=17`, enabling hardware acceleration on mobile NPUs (Neural Processing Units).

### 2.3 Monocular Depth Estimation: Lite-Mono
To estimate distances without a depth sensor, we employ **Lite-Mono**, a lightweight CNN-Transformer hybrid architecture. Lite-Mono is particularly suited for Eera due to its self-supervised nature and low parameter count (~3M).

Key architectural features include:
- **Consecutive Dilated Convolutions (CDC)**: A series of convolutions with varying dilation rates that capture multi-scale texture information without increasing the parameter count.
- **Local-Global Features Interaction (LGFI)**: A lightweight self-attention module that mixes local features with global scene context, enabling the model to understand complex depth relationships across the entire image.

By predicting **disparity** (the inverse of depth), the model remains numerically stable and highly sensitive to near-field objects, which are critical for obstacle avoidance.

---

## 3. Experimental Results

### 3.1 Object Detection Performance
The YOLO11n model was evaluated on a comprehensive validation set. The results demonstrate the model's robustness in identifying critical environmental elements:

| Metric | Value |
| :--- | :--- |
| **True Positives (TP)** | 245 |
| **Precision** | 0.6234 |
| **Recall** | 0.5806 |
| **F1 Score** | 0.6012 |
| **mAP@0.5** | 0.725 |

The model achieves its peak F1 score of **0.65** at a confidence threshold of **0.28**. For mobility assistance, we prioritize recall to minimize "missed" hazards, adjusting the detection threshold dynamically based on environmental complexity.

### 3.2 Depth Estimation Benchmarks
Lite-Mono's performance was benchmarked on the **KITTI Eigen Split**, showing competitive accuracy with a significantly smaller footprint compared to traditional models like Monodepth2.

| Metric | Description | Lite-Mono Result |
| :--- | :--- | :--- |
| **AbsRel** | Mean absolute relative error | 0.107 |
| **δ < 1.25** | Pixels within 25% of ground truth | 0.876 |
| **Parameters** | Model size | ~3.1 (Millions) |

The hybrid CNN-Transformer approach allows Lite-Mono to outperform larger models while maintaining the low latency required for real-time mobile inference ($> 15$ FPS target).

---

## 4. Discussion & Limitations

### 4.1 Scale Ambiguity
A fundamental limitation of monocular depth estimation is **scale ambiguity**. Without a reference point or sensor fusion, the model understands *relative* distance but not absolute metric distance. Eera mitigates this by using normalized disparity as a **Proximity Score** (0-1), defining risk thresholds (e.g., High Risk > 0.65) that are sufficient for generating safety alerts without needing exact meter values.

### 4.2 Environmental Constraints
System performance is sensitive to environmental factors such as low-light conditions, heavy rain, and motion blur. Furthermore, because Lite-Mono was trained on vehicle-mounted cameras (KITTI), there is a height discrepancy when used at pedestrian levels (~1.5m). Future work will involve fine-tuning the depth network on pedestrian-height datasets to improve accuracy for ground-level hazards like potholes or curbs.

---

## 5. Conclusion
Eera demonstrates that a sophisticated assistive vision system can be deployed on standard mobile hardware by combining efficient object detection with self-supervised monocular depth estimation. By optimizing YOLO11n and Lite-Mono for on-device inference, we provide a low-latency, privacy-preserving solution that significantly enhances the mobility and confidence of visually impaired users. Future iterations will focus on expanding the hazard detection set and integrating GPS-based macro-navigation for a holistic travel assistant.
