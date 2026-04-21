from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import YAML

from config import PathConfig, TrainingConfig

DATASET_YAML_NAME = "dataset_ultralytics.yaml"


@dataclass(frozen=True)
class TrainRunSummary:
    run_dir: Path
    best_weights: Path
    last_weights: Path
    train_metrics: dict[str, float]


def dataset_yaml_path(processed_root: Path) -> Path:
    return processed_root / DATASET_YAML_NAME


def build_ultralytics_data_dict(processed_root: Path) -> dict[str, Any]:
    return {
        "path": processed_root.resolve(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": [str(i) for i in range(10)],
        "channels": 3,
    }


def ensure_ultralytics_data_yaml(
    processed_root: Path,
    data_dict: dict[str, Any] | None = None,
) -> Path:
    yaml_path = dataset_yaml_path(processed_root)
    data = build_ultralytics_data_dict(processed_root) if data_dict is None else dict(data_dict)
    YAML.save(yaml_path, data=data)
    check_det_dataset(str(yaml_path), autodownload=False)
    return yaml_path


def train_yolo(
    training_cfg: TrainingConfig,
    paths: PathConfig,
    data_dict: dict[str, Any],
    run_name: str,
) -> tuple[YOLO, TrainRunSummary]:
    paths.runs_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = ensure_ultralytics_data_yaml(paths.processed_dir, data_dict)
    model = YOLO(training_cfg.model_name)
    train_args: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": training_cfg.epochs,
        "imgsz": training_cfg.imgsz,
        "batch": training_cfg.batch,
        "device": training_cfg.device,
        "patience": training_cfg.patience,
        "seed": training_cfg.seed,
        "project": str(paths.runs_dir),
        "name": run_name,
        "exist_ok": True,
        "val": True,
        "plots": True,
    }
    train_args.update(training_cfg.train_overrides)
    result = model.train(
        **train_args,
    )

    trainer = model.trainer
    if trainer is None:
        raise RuntimeError("Ultralytics did not return trainer after training")
    run_dir = Path(trainer.save_dir)
    best_weights = run_dir / "weights" / "best.pt"
    last_weights = run_dir / "weights" / "last.pt"

    metrics: dict[str, float] = {}
    if hasattr(result, "results_dict"):
        metrics = {
            k: float(v)
            for k, v in result.results_dict.items()
            if isinstance(v, (float, int))
        }

    summary = TrainRunSummary(
        run_dir=run_dir,
        best_weights=best_weights,
        last_weights=last_weights,
        train_metrics=metrics,
    )
    return model, summary
