from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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


def _resolve_data_yaml(test_images_dir: Path) -> Path:
    processed_root = test_images_dir.parent.parent
    data_yaml = processed_root / "svhn_ultralytics.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Missing dataset yaml for Ultralytics validation: {data_yaml}. "
            "Run train_yolo() first to generate it."
        )
    return data_yaml


def evaluate_on_test(
    model: YOLO,
    test_images_dir: Path,
    test_labels_dir: Path,
    conf: float,
    iou_thr: float,
    imgsz: int,
    batch: int,
    device: str | int | None = None,
    workers: int = 4,
) -> EvalSummary:
    image_paths = sorted(test_images_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No test images found in {test_images_dir}")

    _ = test_labels_dir  # labels are consumed by Ultralytics dataloader through data YAML.
    data_yaml = _resolve_data_yaml(test_images_dir)
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        conf=conf,
        iou=iou_thr,
        batch=batch,
        device=device,
        workers=workers,
        verbose=False,
        plots=False,
    )

    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    total_gt = int(metrics.nt_per_class.sum()) if metrics.nt_per_class is not None else 0
    total_tp = int(round(recall * total_gt))
    if precision > 0.0:
        total_fp = int(round((total_tp / precision) - total_tp))
    else:
        total_fp = 0
    total_fp = max(total_fp, 0)
    total_fn = max(total_gt - total_tp, 0)

    return EvalSummary(
        map50=map50,
        map50_95=map50_95,
        precision=precision,
        recall=recall,
        # Ultralytics validation API does not expose pairwise matched IoUs directly.
        mean_iou=0.0,
        true_positives=total_tp,
        false_positives=total_fp,
        false_negatives=total_fn,
    )


def save_eval_summary(summary: EvalSummary, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    import json

    output_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
