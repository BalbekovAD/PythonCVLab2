from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from ultralytics import YOLO  # type: ignore[attr-defined]


@dataclass(frozen=True)
class ManualImagePrediction:
    image_path: str
    predicted_number: str
    detections_count: int
    mean_confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ManualInferenceSummary:
    images_dir: str
    total_images: int
    images_with_detections: int
    predictions: list[ManualImagePrediction]

    def to_dict(self) -> dict[str, Any]:
        return {
            "images_dir": self.images_dir,
            "total_images": self.total_images,
            "images_with_detections": self.images_with_detections,
            "predictions": [p.to_dict() for p in self.predictions],
        }


def _sorted_image_paths(images_dir: Path) -> list[Path]:
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    paths: list[Path] = []
    for ext in exts:
        paths.extend(images_dir.glob(ext))
        paths.extend(images_dir.glob(ext.upper()))
    return sorted(set(paths))


def _as_tensor(data: Any, dtype: torch.dtype) -> Tensor:
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().to(dtype=dtype)
    return torch.as_tensor(data, dtype=dtype)


def run_manual_inference(
    model: YOLO,
    images_dir: Path,
    conf: float,
    iou_thr: float,
    imgsz: int,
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

    for image_path in image_paths:
        result = model.predict(
            source=str(image_path),
            imgsz=imgsz,
            conf=conf,
            iou=iou_thr,
            verbose=False,
            device=None,
        )[0]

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

        xyxy = _as_tensor(result.boxes.xyxy, dtype=torch.float32)
        confs = _as_tensor(result.boxes.conf, dtype=torch.float32)
        classes = _as_tensor(result.boxes.cls, dtype=torch.int64)

        order = xyxy[:, 0].argsort()
        classes_sorted = classes[order]
        confs_sorted = confs[order]

        predicted_number = "".join(str(int(cls.item())) for cls in classes_sorted)
        mean_confidence = float(confs_sorted.mean().item()) if len(confs_sorted) else 0.0

        predictions.append(
            ManualImagePrediction(
                image_path=str(image_path),
                predicted_number=predicted_number,
                detections_count=int(len(classes_sorted)),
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
