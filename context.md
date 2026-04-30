# Eera (Effective Eye Replication Agent)

> A mobile assistive vision system for safer outdoor navigation.

## 1. Overview
Eera is an Android assistive app intended to improve situational awareness for blind and low-vision users. It uses the rear camera and on-device AI to detect obstacles, estimate relative distance, and provide voice alerts with low latency.

Eera focuses on **micro-navigation** (hazards directly around the user) and can optionally work with map-based **macro-navigation** for turn-by-turn routing.

## 2. System Goals

| Goal | Description |
|---|---|
| Real-time feedback | Detect relevant hazards fast enough for walking use cases. |
| On-device processing | Minimize cloud dependence and reduce latency/privacy risk. |
| Hands-free interaction | Voice-first control and spoken alerts. |
| Alert quality | Prioritize high-risk hazards and suppress noisy/redundant prompts. |

## 3. Core AI Components

### 3.1 Object and Hazard Detection (YOLO family)
- **Purpose:** Detect common outdoor objects and hazards (for example: people, vehicles, poles, stairs, pothole-like ground anomalies).
- **Why this model class:** YOLO variants are widely used for fast, edge-friendly object detection.
- **Output:** Per-frame class labels, confidence scores, and 2D bounding boxes.

### 3.2 Monocular Depth Estimation (Lite-Mono or similar)
- **Purpose:** Estimate scene depth from a single RGB camera stream.
- **Why this model class:** Most phones do not provide reliable depth sensing in all conditions; monocular depth can run on standard hardware.
- **Output:** A dense depth map used for **relative** distance reasoning.

> Note on accuracy: Monocular depth is typically scale-ambiguous. In practice, distance estimates should be calibrated and treated as approximate unless additional sensor fusion is applied.

## 4. Real-Time Processing Pipeline

1. **Frame capture (CameraX):** Acquire camera frames (commonly around 15-30 FPS depending on device load).
2. **Parallel inference:** Send each frame to:
	- Detection stream (object classes + boxes)
	- Depth stream (relative depth map)
3. **Fusion layer:** Map each detection region onto the depth map and compute an estimated object proximity score.
4. **Risk scoring and filtering:**
	- Prioritize hazards in the forward walking corridor.
	- Elevate ground-level trip risks (steps, pothole-like regions).
	- De-duplicate repeated alerts to avoid audio overload.
5. **Voice output (Android TTS):** Generate concise prompts such as: "Pole ahead, slightly right, about two meters."

## 5. Voice and Navigation Features

- **Speech commands (STT):** Wake word or command set (for example: "Describe scene", "Navigate home", "Stop alerts").
- **Route guidance:** GPS + mapping API provides turn-by-turn directions.
- **Dual-layer guidance:** Route guidance runs alongside local hazard alerts.

## 6. MVP Scope (Practical)

### In Scope (Prototype)
- Android prototype app
- Real-time detection of a limited label set
- Relative distance-based proximity alerts
- Basic voice command handling
- Optional map routing integration

### Out of Scope (Initial Release)
- Medical-grade or safety-certified guidance
- Fully reliable indoor navigation
- iOS parity
- App-store production readiness

## 7. Validation Metrics

Track these metrics during testing:

- Detection precision/recall on target hazards
- Alert latency (camera frame to spoken output)
- False alert rate per minute
- Missed critical hazard rate
- User comfort score (alert usefulness vs. distraction)

## 8. Safety and Limitations

Eera should be presented as an **assistive aid**, not a replacement for a white cane, guide dog, orientation training, or professional mobility support. Performance can degrade in low light, heavy rain, glare, camera blur, and crowded scenes.

## 9. Suggested Tech Stack (Android)

- **Language:** Kotlin
- **Camera:** CameraX
- **Inference:** TensorFlow Lite / ONNX Runtime Mobile
- **Audio I/O:** Android STT + TTS
- **Navigation:** Google Maps Directions API (or equivalent)

## 10. One-Line Value Proposition

Eera helps users hear nearby risks earlier by combining fast object detection with relative depth-aware voice guidance on a standard smartphone.

