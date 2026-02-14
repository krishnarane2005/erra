"""
dataset_builder.py — Dataset download, validation, and exploratory analysis.

This module provides utilities for:
  - Downloading datasets from Kaggle or Roboflow
  - Validating YOLO-format data.yaml files
  - Computing per-class label distribution
  - Visualising annotated sample images

Usage:
    from src.data_pipeline.dataset_builder import (
        download_dataset, validate_data_yaml,
        compute_class_distribution, visualize_samples,
    )
"""

from __future__ import annotations

import glob
import logging
import os
import random
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml

logger = logging.getLogger(__name__)


# ── Dataset Download ─────────────────────────────────────────────────────────


def download_dataset(
    source: str = "kaggle",
    kaggle_slug: str | None = None,
    roboflow_url: str | None = None,
    destination: str | Path = "data/raw",
) -> Path:
    """Download a dataset from Kaggle or Roboflow.

    Parameters
    ----------
    source : str
        One of ``"kaggle"`` or ``"roboflow"``.
    kaggle_slug : str, optional
        Kaggle dataset slug, e.g. ``"chitrakumari/pothole-detection-yolov8"``.
    roboflow_url : str, optional
        Roboflow download URL (direct zip link).
    destination : str or Path
        Directory to save the downloaded dataset.

    Returns
    -------
    Path
        Path to the extracted dataset root.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    if source == "kaggle":
        if kaggle_slug is None:
            raise ValueError("kaggle_slug is required when source='kaggle'.")
        _download_kaggle(kaggle_slug, destination)
    elif source == "roboflow":
        if roboflow_url is None:
            raise ValueError("roboflow_url is required when source='roboflow'.")
        _download_roboflow(roboflow_url, destination)
    else:
        raise ValueError(f"Unsupported source: {source!r}. Use 'kaggle' or 'roboflow'.")

    logger.info("Dataset downloaded to %s", destination)
    return destination


def _download_kaggle(slug: str, destination: Path) -> None:
    """Download and extract a Kaggle dataset."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise ImportError(
            "Install the kaggle package: pip install kaggle"
        ) from exc

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(slug, path=str(destination), unzip=True)
    logger.info("Kaggle dataset '%s' downloaded and extracted.", slug)


def _download_roboflow(url: str, destination: Path) -> None:
    """Download and extract a Roboflow dataset from a direct URL."""
    import urllib.request
    import zipfile

    zip_path = destination / "roboflow_dataset.zip"
    logger.info("Downloading Roboflow dataset from %s ...", url)
    urllib.request.urlretrieve(url, str(zip_path))

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(destination)

    zip_path.unlink()
    logger.info("Roboflow dataset extracted to %s", destination)


# ── Data Validation ──────────────────────────────────────────────────────────


def validate_data_yaml(data_yaml_path: str | Path) -> dict[str, Any]:
    """Validate a YOLO-format ``data.yaml`` file.

    Checks that:
    - The file exists and is valid YAML
    - Required keys (``train``, ``val``, ``names``, ``nc``) are present
    - ``nc`` matches the length of ``names``
    - Referenced image/label directories exist

    Parameters
    ----------
    data_yaml_path : str or Path
        Absolute or relative path to ``data.yaml``.

    Returns
    -------
    dict
        Parsed YAML contents.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If required keys are missing or values are inconsistent.
    """
    path = Path(data_yaml_path)
    if not path.is_file():
        raise FileNotFoundError(f"data.yaml not found: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    # Check required keys
    required_keys = {"train", "val", "names", "nc"}
    missing = required_keys - set(data.keys())
    if missing:
        raise ValueError(f"data.yaml missing required keys: {missing}")

    # Validate nc matches names
    if data["nc"] != len(data["names"]):
        raise ValueError(
            f"nc={data['nc']} does not match len(names)={len(data['names'])}"
        )

    # Validate split paths exist (relative to data.yaml parent)
    root = path.parent
    for split in ("train", "val"):
        split_path = root / data[split]
        if not split_path.exists():
            logger.warning(
                "Split path '%s' does not exist (relative to %s). "
                "This may be resolved if running in a different working directory.",
                data[split],
                root,
            )

    logger.info(
        "data.yaml validated: %d classes — %s",
        data["nc"],
        data["names"],
    )
    return data


# ── Class Distribution ───────────────────────────────────────────────────────


def compute_class_distribution(
    labels_dir: str | Path,
    class_names: list[str] | None = None,
) -> dict[int, int]:
    """Count object instances per class in a labels directory.

    Parameters
    ----------
    labels_dir : str or Path
        Directory containing YOLO ``.txt`` label files.
    class_names : list of str, optional
        Human-readable class names (used for logging only).

    Returns
    -------
    dict[int, int]
        Mapping from class index to instance count.
    """
    labels_dir = Path(labels_dir)
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

    counts: dict[int, int] = {}
    label_files = list(labels_dir.glob("*.txt"))

    for lf in label_files:
        with open(lf) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    counts[cls_id] = counts.get(cls_id, 0) + 1

    # Log summary
    for cls_id in sorted(counts):
        name = class_names[cls_id] if class_names and cls_id < len(class_names) else f"class_{cls_id}"
        logger.info("  %s: %d instances", name, counts[cls_id])

    logger.info("Total: %d instances across %d label files", sum(counts.values()), len(label_files))
    return counts


# ── Sample Visualisation ─────────────────────────────────────────────────────


def visualize_samples(
    images_dir: str | Path,
    labels_dir: str | Path,
    class_names: list[str] | None = None,
    num_samples: int = 6,
    seed: int = 42,
    figsize: tuple[int, int] = (16, 10),
) -> None:
    """Display a grid of annotated sample images.

    Parameters
    ----------
    images_dir : str or Path
        Directory containing images.
    labels_dir : str or Path
        Directory containing YOLO ``.txt`` labels.
    class_names : list of str, optional
        Class names for annotation overlay.
    num_samples : int
        Number of images to display.
    seed : int
        Random seed for reproducible sampling.
    figsize : tuple of int
        Figure size ``(width, height)``.
    """
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)

    image_paths = sorted(
        glob.glob(str(images_dir / "*.jpg"))
        + glob.glob(str(images_dir / "*.png"))
        + glob.glob(str(images_dir / "*.jpeg"))
    )
    if not image_paths:
        logger.warning("No images found in %s", images_dir)
        return

    random.seed(seed)
    samples = random.sample(image_paths, min(num_samples, len(image_paths)))

    cols = min(3, len(samples))
    rows = (len(samples) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.asarray(axes).flatten() if len(samples) > 1 else [axes]

    colors = plt.cm.Set2(np.linspace(0, 1, max(len(class_names or []), 10)))

    for ax, img_path in zip(axes, samples):
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # Draw bounding boxes from label file
        label_path = labels_dir / (Path(img_path).stem + ".txt")
        if label_path.is_file():
            with open(label_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        cx, cy, bw, bh = map(float, parts[1:5])
                        x1 = int((cx - bw / 2) * w)
                        y1 = int((cy - bh / 2) * h)
                        x2 = int((cx + bw / 2) * w)
                        y2 = int((cy + bh / 2) * h)

                        color = tuple(int(c * 255) for c in colors[cls_id % len(colors)][:3])
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                        label = class_names[cls_id] if class_names and cls_id < len(class_names) else str(cls_id)
                        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        ax.imshow(img)
        ax.set_title(Path(img_path).name, fontsize=9)
        ax.axis("off")

    # Hide unused axes
    for ax in axes[len(samples):]:
        ax.axis("off")

    plt.suptitle("Sample Images with Ground Truth", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()
