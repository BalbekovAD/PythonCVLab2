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
    device: str
    workers: int
    patience: int
    seed: int
    conf: float
    iou: float
    batch: int | float = -1
    hsv_h: float = 0.02
    hsv_s: float = 0.5
    hsv_v: float = 0.3
    degrees: float = 2.0
    translate: float = 0.08
    scale: float = 0.35
    shear: float = 1.0
    perspective: float = 0.0003
    fliplr: float = 0.0
    flipud: float = 0.0
    mosaic: float = 0.3
    mixup: float = 0.0
    copy_paste: float = 0.0


@dataclass(frozen=True)
class LabConfig:
    paths: PathConfig
    dataset: DatasetConfig
    training: TrainingConfig
