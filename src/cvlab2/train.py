from __future__ import annotations

from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ultralytics import YOLO  # type: ignore[attr-defined]
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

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


class InMemoryDataDetectionTrainer(DetectionTrainer):
    """Detection trainer that consumes dataset config dict directly, no YAML files."""

    def get_dataset(self) -> dict[str, Any]:
        if not isinstance(self.args.data, dict):
            raise TypeError(
                "Expected 'data' to be a dict with train/val/test paths and class names"
            )
        data = dict(self.args.data)
        required = ("train", "val", "test", "names")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"Missing dataset keys: {missing}")

        data["train"] = str(Path(data["train"]).resolve())
        data["val"] = str(Path(data["val"]).resolve())
        data["test"] = str(Path(data["test"]).resolve())
        data["names"] = {int(k): str(v) for k, v in dict(data["names"]).items()}
        data["nc"] = len(data["names"])
        data["channels"] = int(data.get("channels", 3))
        return data

    def final_eval(self) -> None:
        # Ultralytics final_eval() always calls validator(model=...), and that path
        # requires YAML/classify dataset sources. For in-memory detection dict config
        # we skip this internal stage and perform explicit test evaluation ourselves.
        if isinstance(self.args.data, dict):
            return
        super().final_eval()  # type: ignore[no-untyped-call]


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

    model = YOLO(training_cfg.model_name)
    result = model.train(
        trainer=InMemoryDataDetectionTrainer,
        data=data_dict,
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
        val=False,
        verbose=True,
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
