from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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
    patience: int
    seed: int
    conf: float
    iou: float
    device: int | str | None = None
    batch: int | float = -1


@dataclass(frozen=True)
class LabConfig:
    paths: PathConfig
    dataset: DatasetConfig
    training: TrainingConfig
