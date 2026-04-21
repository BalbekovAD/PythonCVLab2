from __future__ import annotations

from dataclasses import dataclass, field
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
class RoboflowDatasetConfig:
    workspace: str
    project: str
    version: int
    model_format: str
    raw_extract_dir: Path
    api_key: str | None = None


@dataclass(frozen=True)
class CombinedDatasetConfig:
    processed_dir: Path
    train_sources: tuple[str, ...]
    val_sources: tuple[str, ...]
    keep_svhn_test: bool = True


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
    train_overrides: dict[str, float | int] = field(default_factory=dict)


@dataclass(frozen=True)
class TuningConfig:
    model_name: str
    iterations: int
    epochs: int
    imgsz: int
    patience: int
    seed: int
    device: int | str
    batch: int | float = -1
    resume: bool = False


@dataclass(frozen=True)
class LabConfig:
    paths: PathConfig
    dataset: DatasetConfig
    training: TrainingConfig
