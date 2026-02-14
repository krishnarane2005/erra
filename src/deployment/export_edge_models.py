"""
export_edge_models.py — Export trained YOLO models for edge deployment.

Supported formats:
  - ONNX (cross-platform)
  - TFLite (Android)
  - CoreML (iOS)
  - TorchScript
  - OpenVINO

Usage:
    from src.deployment.export_edge_models import export_model, validate_export
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Supported export formats and their file extensions
SUPPORTED_FORMATS = {
    "onnx": ".onnx",
    "tflite": "_saved_model",
    "coreml": ".mlpackage",
    "torchscript": ".torchscript",
    "openvino": "_openvino_model",
    "engine": ".engine",
}


def export_model(
    model: Any,
    format: str,
    imgsz: int = 640,
    half: bool = False,
    int8: bool = False,
    simplify: bool = True,
    opset: int = 17,
    batch: int = 1,
    device: str | None = None,
) -> Path:
    """Export a trained YOLO model to an edge-deployment format.

    Wraps the Ultralytics ``model.export()`` API with logging and validation.

    Parameters
    ----------
    model : ultralytics.YOLO
        Trained YOLO model instance.
    format : str
        Target format (``"onnx"``, ``"tflite"``, ``"coreml"``, etc.).
    imgsz : int
        Input image size for the exported model.
    half : bool
        Export with FP16 precision.
    int8 : bool
        Export with INT8 quantization.
    simplify : bool
        Simplify ONNX graph (only applies to ONNX).
    opset : int
        ONNX opset version.
    batch : int
        Batch size for the exported model.
    device : str, optional
        Device for export (e.g., ``"cpu"``, ``"0"``).

    Returns
    -------
    Path
        Path to the exported model file/directory.

    Raises
    ------
    ValueError
        If the format is not supported.
    """
    format_lower = format.lower()
    if format_lower not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format: {format!r}. "
            f"Supported: {list(SUPPORTED_FORMATS.keys())}"
        )

    logger.info("Exporting model to %s (imgsz=%d, half=%s, int8=%s) ...", format_lower, imgsz, half, int8)

    export_kwargs: dict[str, Any] = {
        "format": format_lower,
        "imgsz": imgsz,
        "half": half,
        "int8": int8,
        "batch": batch,
    }

    if format_lower == "onnx":
        export_kwargs["simplify"] = simplify
        export_kwargs["opset"] = opset

    if device is not None:
        export_kwargs["device"] = device

    start = time.time()
    exported_path = model.export(**export_kwargs)
    elapsed = time.time() - start

    exported_path = Path(exported_path)
    logger.info(
        "✓ Exported to %s in %.1fs — %s",
        format_lower.upper(),
        elapsed,
        exported_path,
    )
    return exported_path


def validate_export(
    model: Any,
    exported_path: str | Path,
    format: str,
    test_image: str | Path | np.ndarray | None = None,
    imgsz: int = 640,
) -> dict[str, Any]:
    """Validate an exported model by running sample inference.

    Parameters
    ----------
    model : ultralytics.YOLO
        Original YOLO model (for comparison).
    exported_path : str or Path
        Path to the exported model.
    format : str
        Export format name.
    test_image : str, Path, or np.ndarray, optional
        Test image for inference. If ``None``, uses a synthetic image.
    imgsz : int
        Input image size.

    Returns
    -------
    dict
        Validation results including ``format``, ``path``, ``file_size_mb``,
        ``inference_time_ms``, ``num_detections``.
    """
    from ultralytics import YOLO

    exported_path = Path(exported_path)

    # Create synthetic test image if none provided
    if test_image is None:
        test_image = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    # Compute file size
    if exported_path.is_file():
        size_mb = exported_path.stat().st_size / (1024 * 1024)
    elif exported_path.is_dir():
        size_mb = sum(f.stat().st_size for f in exported_path.rglob("*") if f.is_file()) / (1024 * 1024)
    else:
        size_mb = 0.0

    # Run inference on exported model
    try:
        exported_model = YOLO(str(exported_path))
        start = time.time()
        results = exported_model(test_image, imgsz=imgsz, verbose=False)
        inference_ms = (time.time() - start) * 1000

        num_detections = len(results[0].boxes) if results else 0
    except Exception as e:
        logger.error("Export validation failed for %s: %s", format, e)
        return {
            "format": format,
            "path": str(exported_path),
            "file_size_mb": round(size_mb, 2),
            "inference_time_ms": -1,
            "num_detections": -1,
            "error": str(e),
        }

    result = {
        "format": format,
        "path": str(exported_path),
        "file_size_mb": round(size_mb, 2),
        "inference_time_ms": round(inference_ms, 1),
        "num_detections": num_detections,
    }

    logger.info(
        "✓ %s validation passed — %.1f MB, %.1f ms inference, %d detections",
        format.upper(),
        size_mb,
        inference_ms,
        num_detections,
    )
    return result
