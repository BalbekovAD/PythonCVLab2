"""CV Lab 2 package: YOLOv11 fine-tuning on SVHN."""

from .config import DatasetConfig, LabConfig, PathConfig, TrainingConfig
from .eval_metrics import EvalSummary
from .manual_inference import ManualImagePrediction, ManualInferenceSummary

__all__ = [
    "DatasetConfig",
    "EvalSummary",
    "LabConfig",
    "ManualImagePrediction",
    "ManualInferenceSummary",
    "PathConfig",
    "TrainingConfig",
]
