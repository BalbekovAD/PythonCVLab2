from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class PathConfig:
    root: Path
    data_dir: Path
    raw_dir: Path
    processed_dir: Path
    artifacts_dir: Path
    runs_dir: Path
    metrics_dir: Path


@dataclass(frozen=True)
class DatasetConfig:
    train_url: str
    test_url: str
    seed: int
    val_ratio: float


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str
    epochs: int
    imgsz: int
    batch: int
    device: str
    workers: int
    patience: int
    seed: int
    conf: float
    iou: float


@dataclass(frozen=True)
class LabConfig:
    paths: PathConfig
    dataset: DatasetConfig
    training: TrainingConfig


def build_lab_config(mode: Literal["full", "smoke"] = "full") -> LabConfig:
    root = Path(__file__).resolve().parents[2]
    paths = PathConfig(
        root=root,
        data_dir=root / "data",
        raw_dir=root / "data" / "raw",
        processed_dir=root / "data" / "processed" / "svhn_yolo",
        artifacts_dir=root / "artifacts",
        runs_dir=root / "artifacts" / "runs",
        metrics_dir=root / "artifacts" / "metrics",
    )

    dataset = DatasetConfig(
        train_url="http://ufldl.stanford.edu/housenumbers/train.tar.gz",
        test_url="http://ufldl.stanford.edu/housenumbers/test.tar.gz",
        seed=42,
        val_ratio=0.1,
    )

    epochs = 25 if mode == "full" else 1
    training = TrainingConfig(
        model_name="yolo11n.pt",
        epochs=epochs,
        imgsz=320,
        batch=64,
        device="0",
        workers=8,
        patience=10,
        seed=42,
        conf=0.25,
        iou=0.5,
    )

    return LabConfig(paths=paths, dataset=dataset, training=training)
