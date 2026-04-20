from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO


@dataclass(frozen=True)
class ManualImagePrediction:
    image_path: str
    predicted_number: str
    detections_count: int
    mean_confidence: float


@dataclass(frozen=True)
class ManualInferenceSummary:
    images_dir: str
    total_images: int
    images_with_detections: int
    predictions: list[ManualImagePrediction]


def _sorted_image_paths(images_dir: Path) -> list[Path]:
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    paths: list[Path] = []
    for ext in exts:
        paths.extend(images_dir.glob(ext))
        paths.extend(images_dir.glob(ext.upper()))
    return sorted(set(paths))


def run_manual_inference(
    model: YOLO,
    images_dir: Path,
    conf: float,
    iou_thr: float,
    imgsz: int,
    batch: int,
) -> ManualInferenceSummary:
    image_paths = _sorted_image_paths(images_dir)
    if not image_paths:
        return ManualInferenceSummary(
            images_dir=str(images_dir),
            total_images=0,
            images_with_detections=0,
            predictions=[],
        )

    predictions: list[ManualImagePrediction] = []
    images_with_detections = 0
    prediction_results = model.predict(
        source=[str(image_path) for image_path in image_paths],
        imgsz=imgsz,
        conf=conf,
        iou=iou_thr,
        verbose=False,
        batch=batch,
        device=None,
        stream=True,
    )

    for image_path, result in zip(image_paths, prediction_results, strict=True):
        if result.boxes is None or len(result.boxes) == 0:
            predictions.append(
                ManualImagePrediction(
                    image_path=str(image_path),
                    predicted_number="",
                    detections_count=0,
                    mean_confidence=0.0,
                )
            )
            continue

        order = result.boxes.xyxy[:, 0].argsort()
        class_ids = result.boxes.cls[order].int().tolist()
        confs_sorted = result.boxes.conf[order]

        predicted_number = "".join(str(result.names[class_id]) for class_id in class_ids)
        mean_confidence = float(confs_sorted.mean().item()) if len(confs_sorted) else 0.0

        predictions.append(
            ManualImagePrediction(
                image_path=str(image_path),
                predicted_number=predicted_number,
                detections_count=len(class_ids),
                mean_confidence=mean_confidence,
            )
        )
        images_with_detections += 1

    return ManualInferenceSummary(
        images_dir=str(images_dir),
        total_images=len(image_paths),
        images_with_detections=images_with_detections,
        predictions=predictions,
    )
