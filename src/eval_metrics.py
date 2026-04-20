from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import box_iou

from train import ensure_ultralytics_data_yaml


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


def _collect_matched_ious(
    preds: dict[str, torch.Tensor],
    batch: dict[str, Any],
    iou_thr: float,
) -> list[float]:
    if batch["cls"].shape[0] == 0 or preds["cls"].shape[0] == 0:
        return []

    iou = box_iou(batch["bboxes"], preds["bboxes"])
    iou *= batch["cls"][:, None] == preds["cls"]
    x = torch.where(iou > iou_thr)
    if x[0].shape[0] == 0:
        return []

    # Mirror Ultralytics matching order so the IoU summary stays aligned with validator semantics.
    matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).cpu().numpy()
    if matches.shape[0] > 1:
        matches = matches[matches[:, 2].argsort()[::-1]]
        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
        matches = matches[matches[:, 2].argsort()[::-1]]
        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
    return matches[:, 2].astype(float).tolist()


class EvalDetectionValidator(DetectionValidator):
    def init_metrics(self, model: torch.nn.Module) -> None:
        super().init_metrics(model)
        self._matched_ious: list[float] = []

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        super().update_metrics(preds, batch)

        for si, pred in enumerate(preds):
            pbatch = self._prepare_batch(si, batch)
            predn = self._prepare_pred(pred)
            if not self.args.plots:
                self.confusion_matrix.process_batch(predn, pbatch, conf=self.args.conf, iou_thres=self.args.iou)
            self._matched_ious.extend(_collect_matched_ious(predn, pbatch, iou_thr=float(self.args.iou)))

    def finalize_metrics(self) -> None:
        super().finalize_metrics()
        self.metrics.mean_iou = float(np.mean(self._matched_ious)) if self._matched_ious else 0.0


def _resolve_data_yaml(test_images_dir: Path) -> Path:
    processed_root = test_images_dir.parent.parent
    return ensure_ultralytics_data_yaml(processed_root)


def _extract_detection_counts(metrics: Any) -> tuple[int, int, int]:
    confusion_matrix = getattr(metrics, "confusion_matrix", None)
    if confusion_matrix is None:
        raise RuntimeError("Ultralytics validation did not expose confusion_matrix")

    tp_per_class, fp_per_class = confusion_matrix.tp_fp()
    fn_per_class = confusion_matrix.matrix.sum(0)[:-1] - tp_per_class
    total_tp = int(round(float(tp_per_class.sum())))
    total_fp = int(round(float(fp_per_class.sum())))
    total_fn = int(round(float(fn_per_class.sum())))
    return total_tp, total_fp, total_fn


def evaluate_on_test(
    model: YOLO,
    test_images_dir: Path,
    conf: float,
    iou_thr: float,
    imgsz: int,
    batch: int,
    device: str | int | None = None,
) -> EvalSummary:
    image_paths = sorted(test_images_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No test images found in {test_images_dir}")

    data_yaml = _resolve_data_yaml(test_images_dir)
    metrics = model.val(
        validator=EvalDetectionValidator,
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        conf=conf,
        iou=iou_thr,
        batch=batch,
        device=device,
        verbose=False,
        plots=False,
    )

    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    total_tp, total_fp, total_fn = _extract_detection_counts(metrics)
    mean_iou = float(getattr(metrics, "mean_iou", 0.0))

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
    output_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
