"""
format_converter.py — Convert annotation formats to YOLO txt.

Supported conversions:
  - Pascal VOC (XML) → YOLO txt
  - COCO (JSON)      → YOLO txt

Usage:
    from src.data_pipeline.format_converter import voc_to_yolo, coco_to_yolo
"""

from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET
from pathlib import Path

logger = logging.getLogger(__name__)


# ── Pascal VOC → YOLO ────────────────────────────────────────────────────────


def voc_to_yolo(
    voc_dir: str | Path,
    output_dir: str | Path,
    class_names: list[str],
) -> int:
    """Convert Pascal VOC XML annotations to YOLO txt format.

    Parameters
    ----------
    voc_dir : str or Path
        Directory containing ``.xml`` annotation files.
    output_dir : str or Path
        Directory to write ``.txt`` label files.
    class_names : list of str
        Ordered class names (index = class ID).

    Returns
    -------
    int
        Number of files converted.
    """
    voc_dir = Path(voc_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(voc_dir.glob("*.xml"))
    if not xml_files:
        logger.warning("No XML files found in %s", voc_dir)
        return 0

    converted = 0
    for xml_path in xml_files:
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()

            size = root.find("size")
            if size is None:
                logger.warning("Skipping %s — missing <size>", xml_path.name)
                continue

            img_w = int(size.findtext("width", "0"))
            img_h = int(size.findtext("height", "0"))
            if img_w == 0 or img_h == 0:
                logger.warning("Skipping %s — invalid dimensions", xml_path.name)
                continue

            lines: list[str] = []
            for obj in root.iter("object"):
                cls_name = obj.findtext("name", "").strip()
                if cls_name not in class_names:
                    logger.warning(
                        "Unknown class '%s' in %s — skipping object",
                        cls_name,
                        xml_path.name,
                    )
                    continue

                cls_id = class_names.index(cls_name)
                bbox = obj.find("bndbox")
                if bbox is None:
                    continue

                xmin = float(bbox.findtext("xmin", "0"))
                ymin = float(bbox.findtext("ymin", "0"))
                xmax = float(bbox.findtext("xmax", "0"))
                ymax = float(bbox.findtext("ymax", "0"))

                # Convert to YOLO normalized center format
                cx = (xmin + xmax) / 2.0 / img_w
                cy = (ymin + ymax) / 2.0 / img_h
                bw = (xmax - xmin) / img_w
                bh = (ymax - ymin) / img_h

                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            # Write label file
            txt_path = output_dir / (xml_path.stem + ".txt")
            with open(txt_path, "w") as f:
                f.write("\n".join(lines))

            converted += 1

        except ET.ParseError:
            logger.error("Failed to parse XML: %s", xml_path.name)

    logger.info("Converted %d / %d VOC files to YOLO format.", converted, len(xml_files))
    return converted


# ── COCO → YOLO ──────────────────────────────────────────────────────────────


def coco_to_yolo(
    coco_json: str | Path,
    output_dir: str | Path,
    class_names: list[str] | None = None,
) -> int:
    """Convert COCO JSON annotations to YOLO txt format.

    Parameters
    ----------
    coco_json : str or Path
        Path to COCO annotation JSON file.
    output_dir : str or Path
        Directory to write ``.txt`` label files.
    class_names : list of str, optional
        Class names to include. If ``None``, all categories are included
        and ordered by COCO category ID.

    Returns
    -------
    int
        Number of image label files created.
    """
    coco_json = Path(coco_json)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(coco_json) as f:
        coco = json.load(f)

    # Build category ID → YOLO class ID mapping
    categories = sorted(coco["categories"], key=lambda c: c["id"])
    if class_names is not None:
        cat_name_to_id = {c["name"]: i for i, c in enumerate(categories) if c["name"] in class_names}
    else:
        cat_name_to_id = {c["name"]: i for i, c in enumerate(categories)}

    cat_id_to_yolo_id = {}
    for cat in categories:
        if cat["name"] in cat_name_to_id:
            cat_id_to_yolo_id[cat["id"]] = cat_name_to_id[cat["name"]]

    # Build image ID → dimensions mapping
    images = {img["id"]: img for img in coco["images"]}

    # Group annotations by image ID
    img_annotations: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        if img_id not in img_annotations:
            img_annotations[img_id] = []
        img_annotations[img_id].append(ann)

    created = 0
    for img_id, anns in img_annotations.items():
        img_info = images.get(img_id)
        if img_info is None:
            continue

        img_w = img_info["width"]
        img_h = img_info["height"]
        file_name = Path(img_info["file_name"]).stem

        lines: list[str] = []
        for ann in anns:
            cat_id = ann["category_id"]
            if cat_id not in cat_id_to_yolo_id:
                continue

            yolo_cls = cat_id_to_yolo_id[cat_id]
            x, y, w, h = ann["bbox"]  # COCO: [x_min, y_min, width, height]

            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h

            lines.append(f"{yolo_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        txt_path = output_dir / f"{file_name}.txt"
        with open(txt_path, "w") as f:
            f.write("\n".join(lines))
        created += 1

    logger.info("Converted COCO annotations for %d images to YOLO format.", created)
    return created


# ── Verification ─────────────────────────────────────────────────────────────


def verify_conversion(
    labels_dir: str | Path,
    expected_classes: int,
    sample_size: int = 100,
) -> dict[str, int | float]:
    """Verify converted YOLO label files for common issues.

    Checks for:
    - Empty label files
    - Out-of-range class IDs
    - Out-of-range bounding box coordinates
    - Improperly formatted lines

    Parameters
    ----------
    labels_dir : str or Path
        Directory containing ``.txt`` label files.
    expected_classes : int
        Expected number of classes (max class ID = expected_classes - 1).
    sample_size : int
        Max number of files to check.

    Returns
    -------
    dict
        Statistics: ``total_files``, ``empty_files``, ``invalid_lines``,
        ``out_of_range_classes``, ``out_of_range_coords``.
    """
    labels_dir = Path(labels_dir)
    label_files = sorted(labels_dir.glob("*.txt"))[:sample_size]

    stats = {
        "total_files": len(label_files),
        "empty_files": 0,
        "invalid_lines": 0,
        "out_of_range_classes": 0,
        "out_of_range_coords": 0,
    }

    for lf in label_files:
        with open(lf) as f:
            lines = f.readlines()

        if not lines or all(line.strip() == "" for line in lines):
            stats["empty_files"] += 1
            continue

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                stats["invalid_lines"] += 1
                continue

            try:
                cls_id = int(parts[0])
                coords = [float(p) for p in parts[1:5]]
            except ValueError:
                stats["invalid_lines"] += 1
                continue

            if cls_id < 0 or cls_id >= expected_classes:
                stats["out_of_range_classes"] += 1

            if any(c < 0.0 or c > 1.0 for c in coords):
                stats["out_of_range_coords"] += 1

    logger.info("Verification results: %s", stats)
    return stats
