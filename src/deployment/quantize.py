"""
quantize.py — Model quantization and benchmarking for mobile deployment.

Provides utilities to:
  - Quantize models to INT8/FP16 via Ultralytics export flags
  - Benchmark inference speed and accuracy across formats

Usage:
    from src.deployment.quantize import quantize_model, benchmark_model
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def quantize_model(
    model: Any,
    format: str = "tflite",
    int8: bool = True,
    half: bool = False,
    imgsz: int = 640,
    data: str | None = None,
) -> Path:
    """Quantize a YOLO model for efficient edge inference.

    This is a convenience wrapper around ``model.export()`` that focuses on
    quantization parameters.

    Parameters
    ----------
    model : ultralytics.YOLO
        Trained YOLO model instance.
    format : str
        Target format (``"tflite"``, ``"onnx"``, ``"engine"``).
    int8 : bool
        Apply INT8 quantization (requires calibration data).
    half : bool
        Apply FP16 half-precision.
    imgsz : int
        Input image size.
    data : str, optional
        Path to ``data.yaml`` for INT8 calibration data.

    Returns
    -------
    Path
        Path to the quantized model.
    """
    logger.info(
        "Quantizing model → %s (int8=%s, half=%s, imgsz=%d)",
        format,
        int8,
        half,
        imgsz,
    )

    export_kwargs: dict[str, Any] = {
        "format": format,
        "imgsz": imgsz,
        "int8": int8,
        "half": half,
    }

    if data is not None:
        export_kwargs["data"] = data

    start = time.time()
    exported_path = model.export(**export_kwargs)
    elapsed = time.time() - start

    exported_path = Path(exported_path)
    logger.info("✓ Quantized model saved to %s (%.1fs)", exported_path, elapsed)
    return exported_path


def benchmark_model(
    model_path: str | Path,
    imgsz: int = 640,
    num_warmup: int = 5,
    num_iterations: int = 50,
    device: str = "cpu",
) -> dict[str, Any]:
    """Benchmark inference speed and model size.

    Parameters
    ----------
    model_path : str or Path
        Path to the model file (any format supported by Ultralytics).
    imgsz : int
        Input image size.
    num_warmup : int
        Number of warmup iterations (not timed).
    num_iterations : int
        Number of timed iterations.
    device : str
        Device to run benchmark on (``"cpu"``, ``"0"``).

    Returns
    -------
    dict
        Benchmark results including ``model_path``, ``file_size_mb``,
        ``avg_inference_ms``, ``min_ms``, ``max_ms``, ``fps``.
    """
    from ultralytics import YOLO

    model_path = Path(model_path)
    logger.info("Benchmarking %s on device=%s ...", model_path.name, device)

    # Compute model size
    if model_path.is_file():
        size_mb = model_path.stat().st_size / (1024 * 1024)
    elif model_path.is_dir():
        size_mb = sum(f.stat().st_size for f in model_path.rglob("*") if f.is_file()) / (1024 * 1024)
    else:
        size_mb = 0.0

    # Load model
    model = YOLO(str(model_path))

    # Create synthetic test image
    dummy_img = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    # Warm up
    for _ in range(num_warmup):
        model(dummy_img, imgsz=imgsz, verbose=False, device=device)

    # Timed runs
    timings: list[float] = []
    for _ in range(num_iterations):
        start = time.time()
        model(dummy_img, imgsz=imgsz, verbose=False, device=device)
        timings.append((time.time() - start) * 1000)

    avg_ms = np.mean(timings)
    min_ms = np.min(timings)
    max_ms = np.max(timings)
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    result = {
        "model_path": str(model_path),
        "file_size_mb": round(size_mb, 2),
        "avg_inference_ms": round(float(avg_ms), 1),
        "min_ms": round(float(min_ms), 1),
        "max_ms": round(float(max_ms), 1),
        "fps": round(float(fps), 1),
        "device": device,
        "num_iterations": num_iterations,
    }

    logger.info(
        "✓ Benchmark: %.1f ms avg (%.1f FPS) | size: %.1f MB | device: %s",
        avg_ms,
        fps,
        size_mb,
        device,
    )
    return result
