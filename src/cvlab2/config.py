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

