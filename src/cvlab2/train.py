from __future__ import annotations

from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ultralytics import YOLO  # type: ignore[attr-defined]
from ultralytics.models.yolo.detect import DetectionValidator

from .config import PathConfig, TrainingConfig


@dataclass(frozen=True)
class TrainRunSummary:
    run_dir: Path
    best_weights: Path
    last_weights: Path
    train_metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["run_dir"] = str(data["run_dir"])
        data["best_weights"] = str(data["best_weights"])
        data["last_weights"] = str(data["last_weights"])
        return data


def _normalize_data_dict(data_dict: dict[str, Any]) -> dict[str, Any]:
    data = dict(data_dict)
    required = ("train", "val", "test", "names")
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"Missing dataset keys: {missing}")

    data["path"] = str(Path(data.get("path", ".")).resolve())
    data["train"] = str(Path(data["train"]).resolve())
    data["val"] = str(Path(data["val"]).resolve())
    data["test"] = str(Path(data["test"]).resolve())
    data["names"] = {int(k): str(v) for k, v in dict(data["names"]).items()}
    data["nc"] = len(data["names"])
    data["channels"] = int(data.get("channels", 3))
    return data


def _write_data_yaml(data: dict[str, Any], yaml_path: Path) -> Path:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    names = data["names"]
    lines = [
        f"path: {data['path']}",
        f"train: {data['train']}",
        f"val: {data['val']}",
        f"test: {data['test']}",
        "names:",
    ]
    for idx in sorted(names):
        lines.append(f"  {int(idx)}: \"{names[idx]}\"")
    lines.append(f"nc: {data['nc']}")
    lines.append(f"channels: {data['channels']}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def _clear_label_caches(data: dict[str, Any]) -> None:
    for split in ("train", "val", "test"):
        image_dir = Path(data[split]).resolve()
        labels_dir = image_dir.parent.parent / "labels" / image_dir.name
        cache_path = labels_dir.with_suffix(".cache")
        if cache_path.exists():
            cache_path.unlink()


def build_ultralytics_data_dict(processed_root: Path) -> dict[str, Any]:
    return {
        "path": str(processed_root.resolve()),
        "train": str((processed_root / "images" / "train").resolve()),
        "val": str((processed_root / "images" / "val").resolve()),
        "test": str((processed_root / "images" / "test").resolve()),
        "names": {i: str(i) for i in range(10)},
        "channels": 3,
    }


def train_yolo(
    training_cfg: TrainingConfig,
    paths: PathConfig,
    data_dict: dict[str, Any],
    run_name: str,
) -> tuple[YOLO, TrainRunSummary]:
    paths.runs_dir.mkdir(parents=True, exist_ok=True)
    normalized_data = _normalize_data_dict(data_dict)
    _clear_label_caches(normalized_data)
    data_yaml = _write_data_yaml(normalized_data, paths.processed_dir / "svhn_ultralytics.yaml")

    model = YOLO(training_cfg.model_name)
    result = model.train(
        data=str(data_yaml),
        epochs=training_cfg.epochs,
        imgsz=training_cfg.imgsz,
        batch=training_cfg.batch,
        device=training_cfg.device,
        workers=training_cfg.workers,
        patience=training_cfg.patience,
        seed=training_cfg.seed,
        project=str(paths.runs_dir),
        name=run_name,
        exist_ok=True,
        val=True,
        plots=True,
        hsv_h=training_cfg.hsv_h,
        hsv_s=training_cfg.hsv_s,
        hsv_v=training_cfg.hsv_v,
        degrees=training_cfg.degrees,
        translate=training_cfg.translate,
        scale=training_cfg.scale,
        shear=training_cfg.shear,
        perspective=training_cfg.perspective,
        fliplr=training_cfg.fliplr,
        flipud=training_cfg.flipud,
        mosaic=training_cfg.mosaic,
        mixup=training_cfg.mixup,
        copy_paste=training_cfg.copy_paste,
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


def build_test_validator(model: YOLO, data_dict: dict[str, Any]) -> DetectionValidator:
    trainer = model.trainer
    if trainer is None:
        raise RuntimeError("Model has no trainer attached. Train the model before evaluation.")

    # Build loader for the official test split while keeping all other settings unchanged.
    test_loader = trainer.get_dataloader(
        data_dict["test"],
        batch_size=trainer.batch_size,
        rank=-1,
        mode="val",
    )
    validator = DetectionValidator(
        dataloader=test_loader,
        save_dir=Path(trainer.save_dir),
        args=copy(trainer.args),
        _callbacks=trainer.callbacks,
    )
    validator.args.split = "test"
    return validator
