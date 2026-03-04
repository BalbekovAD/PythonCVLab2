"""CV Lab 2 package: YOLOv11 fine-tuning on SVHN."""

from .config import DatasetConfig, LabConfig, PathConfig, TrainingConfig
from .eval_metrics import EvalSummary

__all__ = [
    "DatasetConfig",
    "EvalSummary",
    "LabConfig",
    "PathConfig",
    "TrainingConfig",
]
