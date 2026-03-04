"""CV Lab 2 package: YOLOv11 fine-tuning on SVHN."""

from .config import DatasetConfig, LabConfig, PathConfig, TrainingConfig, build_lab_config
from .eval_metrics import EvalSummary
from .system_check import SystemCheckResult, run_system_check

__all__ = [
    "DatasetConfig",
    "EvalSummary",
    "LabConfig",
    "PathConfig",
    "SystemCheckResult",
    "TrainingConfig",
    "build_lab_config",
    "run_system_check",
]
