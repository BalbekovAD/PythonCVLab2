from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO
from ultralytics.utils import YAML

from config import TuningConfig

BEST_HYPERPARAMETERS_FILE_NAME = "best_hyperparameters.yaml"
TUNING_RESULTS_FILE_NAME = "tune_results.ndjson"
TUNING_FITNESS_KEY = "fitness"
TUNABLE_HYPERPARAMETERS = frozenset(
    {
        "lr0",
        "lrf",
        "momentum",
        "weight_decay",
        "warmup_epochs",
        "warmup_momentum",
        "box",
        "cls",
        "cls_pw",
        "dfl",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "degrees",
        "translate",
        "scale",
        "shear",
        "perspective",
        "flipud",
        "fliplr",
        "bgr",
        "mosaic",
        "mixup",
        "cutmix",
        "copy_paste",
        "close_mosaic",
    }
)


def _is_valid_tuning_run(run_dir: Path) -> bool:
    return (
        run_dir.is_dir()
        and (run_dir / BEST_HYPERPARAMETERS_FILE_NAME).exists()
        and (run_dir / TUNING_RESULTS_FILE_NAME).exists()
    )


def run_hyperparameter_tuning(
    tuning_cfg: TuningConfig,
    data_yaml: Path,
    project_dir: Path,
    run_name: str,
) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("Hyperparameter tuning requires CUDA.")

    project_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(tuning_cfg.model_name)
    model.tune(
        data=str(data_yaml),
        iterations=tuning_cfg.iterations,
        epochs=tuning_cfg.epochs,
        imgsz=tuning_cfg.imgsz,
        batch=tuning_cfg.batch,
        device=tuning_cfg.device,
        patience=tuning_cfg.patience,
        seed=tuning_cfg.seed,
        optimizer="auto",
        plots=False,
        project=str(project_dir),
        name=run_name,
        resume=tuning_cfg.resume,
    )

    tuning_dir = find_latest_tuning_run(project_dir, run_name)
    if tuning_dir is None:
        raise FileNotFoundError(
            f"Ultralytics tuning finished but no tuning artifacts were found for run '{run_name}'."
        )
    return tuning_dir


def find_latest_tuning_run(runs_dir: Path, tuning_run_name: str) -> Path | None:
    pattern = re.compile(rf"^{re.escape(tuning_run_name)}(\d+)?$")
    candidates = sorted(
        (path for path in runs_dir.iterdir() if pattern.fullmatch(path.name)),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ) if runs_dir.exists() else []

    for candidate in candidates:
        if _is_valid_tuning_run(candidate):
            return candidate
    return None


def load_best_hyperparameters(tuning_dir: Path) -> dict[str, float | int]:
    yaml_path = tuning_dir / BEST_HYPERPARAMETERS_FILE_NAME
    if not yaml_path.exists():
        raise FileNotFoundError(f"Best hyperparameters file not found: {yaml_path}")

    loaded = YAML.load(yaml_path)
    if not isinstance(loaded, dict):
        raise RuntimeError(f"Unexpected hyperparameters payload in {yaml_path}")

    return {
        key: value
        for key, value in loaded.items()
        if key in TUNABLE_HYPERPARAMETERS and isinstance(value, (int, float))
    }


def load_tuning_records(tuning_dir: Path) -> list[dict[str, Any]]:
    results_path = tuning_dir / TUNING_RESULTS_FILE_NAME
    if not results_path.exists():
        raise FileNotFoundError(f"Tuning results file not found: {results_path}")

    with results_path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
