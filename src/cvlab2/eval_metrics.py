from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import torch
from torch import Tensor
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm
from ultralytics import YOLO  # type: ignore[attr-defined]


@dataclass(frozen=True)
class EvalSummary:
    map50: float
    map50_95: float
    precision: float
    recall: float
    mean_iou: float
    true_positives: int
    false_positives: int
    false_negatives: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _xywhn_to_xyxy(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    x_center, y_center, w_norm, h_norm = box
    w = w_norm * width
    h = h_norm * height
    x = x_center * width
    y = y_center * height
    x1 = x - w / 2.0
    y1 = y - h / 2.0
    x2 = x + w / 2.0
    y2 = y + h / 2.0
    return x1, y1, x2, y2


def _load_gt_for_image(labels_dir: Path, image_path: Path) -> tuple[Tensor, Tensor]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    height, width = image.shape[:2]

    label_path = labels_dir / f"{image_path.stem}.txt"
    if not label_path.exists():
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)

    boxes: list[list[float]] = []
    labels: list[int] = []
    with label_path.open("r", encoding="utf-8") as file:
        for raw in file:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Invalid YOLO label line in {label_path}: {line}")
            cls_id = int(parts[0])
            xc, yc, ww, hh = (float(x) for x in parts[1:])
            x1, y1, x2, y2 = _xywhn_to_xyxy((xc, yc, ww, hh), width=width, height=height)
            boxes.append([x1, y1, x2, y2])
            labels.append(cls_id)

    return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.int64)


def _box_iou(a: Tensor, b: Tensor) -> Tensor:
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]), dtype=torch.float32)

    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    area_a = ((a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0))[:, None]
    area_b = ((b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0))[None, :]
    union = area_a + area_b - inter
    union = torch.where(union > 0, union, torch.ones_like(union))
    return inter / union


def _as_tensor(data: Any, dtype: torch.dtype) -> Tensor:
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().to(dtype=dtype)
    return torch.as_tensor(data, dtype=dtype)


def _match_stats(
    pred_boxes: Tensor,
    pred_labels: Tensor,
    gt_boxes: Tensor,
    gt_labels: Tensor,
    iou_thr: float,
) -> tuple[int, int, int, list[float]]:
    if pred_boxes.numel() == 0 and gt_boxes.numel() == 0:
        return 0, 0, 0, []
    if pred_boxes.numel() == 0:
        return 0, 0, int(gt_boxes.shape[0]), []
    if gt_boxes.numel() == 0:
        return 0, int(pred_boxes.shape[0]), 0, []

    ious = _box_iou(pred_boxes, gt_boxes)
    matched_gt: set[int] = set()
    tp = 0
    fp = 0
    matched_ious: list[float] = []

    for pred_idx in range(pred_boxes.shape[0]):
        cls_matches = torch.where(pred_labels[pred_idx] == gt_labels)[0]
        if cls_matches.numel() == 0:
            fp += 1
            continue

        iou_row = ious[pred_idx, cls_matches]
        max_iou, local_idx = torch.max(iou_row, dim=0)
        gt_idx = int(cls_matches[int(local_idx)])

        if float(max_iou) >= iou_thr and gt_idx not in matched_gt:
            matched_gt.add(gt_idx)
            tp += 1
            matched_ious.append(float(max_iou))
        else:
            fp += 1

    fn = int(gt_boxes.shape[0] - len(matched_gt))
    return tp, fp, fn, matched_ious


def evaluate_on_test(
    model: YOLO,
    test_images_dir: Path,
    test_labels_dir: Path,
    conf: float,
    iou_thr: float,
    imgsz: int,
) -> EvalSummary:
    image_paths = sorted(test_images_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No test images found in {test_images_dir}")

    map_metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

    total_tp = 0
    total_fp = 0
    total_fn = 0
    all_matched_ious: list[float] = []

    for image_path in tqdm(image_paths, desc="eval:test"):
        gt_boxes, gt_labels = _load_gt_for_image(test_labels_dir, image_path)

        prediction = model.predict(
            source=str(image_path),
            imgsz=imgsz,
            conf=conf,
            iou=iou_thr,
            verbose=False,
            device='cuda',
        )[0]

        if prediction.boxes is not None:
            pred_boxes = _as_tensor(prediction.boxes.xyxy, dtype=torch.float32)
            pred_scores = _as_tensor(prediction.boxes.conf, dtype=torch.float32)
            pred_labels = _as_tensor(prediction.boxes.cls, dtype=torch.int64)
        else:
            pred_boxes = torch.zeros((0, 4), dtype=torch.float32)
            pred_scores = torch.zeros((0,), dtype=torch.float32)
            pred_labels = torch.zeros((0,), dtype=torch.int64)

        map_metric.update(
            preds=[{"boxes": pred_boxes, "scores": pred_scores, "labels": pred_labels}],
            target=[{"boxes": gt_boxes, "labels": gt_labels}],
        )

        tp, fp, fn, matched_ious = _match_stats(
            pred_boxes=pred_boxes,
            pred_labels=pred_labels,
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            iou_thr=iou_thr,
        )
        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_matched_ious.extend(matched_ious)

    metric_values = map_metric.compute()
    map50 = float(metric_values["map_50"].item())
    map50_95 = float(metric_values["map"].item())

    precision = float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
    recall = float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else 0.0
    mean_iou = float(sum(all_matched_ious) / len(all_matched_ious)) if all_matched_ious else 0.0

    return EvalSummary(
        map50=map50,
        map50_95=map50_95,
        precision=precision,
        recall=recall,
        mean_iou=mean_iou,
        true_positives=total_tp,
        false_positives=total_fp,
        false_negatives=total_fn,
    )


def save_eval_summary(summary: EvalSummary, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    import json

    output_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
