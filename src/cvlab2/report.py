from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from .config import LabConfig, build_lab_config
from .eval_metrics import EvalSummary, evaluate_on_test, save_eval_summary
from .svhn_convert import PreparedDatasetSummary, prepare_svhn_yolo
from .svhn_download import DownloadSummary, download_svhn
from .system_check import SystemCheckResult, run_system_check
from .train import TrainRunSummary, build_ultralytics_data_dict, train_yolo


@dataclass(frozen=True)
class PipelineSummary:
    mode: str
    system: SystemCheckResult
    download: DownloadSummary
    prepared: PreparedDatasetSummary
    train: TrainRunSummary
    evaluation: EvalSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "system": self.system.to_dict(),
            "download": self.download.to_dict(),
            "prepared": self.prepared.to_dict(),
            "train": self.train.to_dict(),
            "evaluation": self.evaluation.to_dict(),
        }


def run_pipeline(mode: Literal["full", "smoke"] = "full") -> PipelineSummary:
    cfg: LabConfig = build_lab_config(mode=mode)

    system = run_system_check()
    if system.missing_modules:
        missing = ", ".join(system.missing_modules)
        raise RuntimeError(f"Missing modules in environment: {missing}")
    if not system.nvidia_smi_ok:
        raise RuntimeError("nvidia-smi is not available in WSL")
    if not system.cuda_available:
        raise RuntimeError("torch.cuda.is_available() is False")
    if not system.cuda_arch_supported:
        raise RuntimeError(
            system.cuda_warning
            or "GPU architecture is not supported by current torch build"
        )

    download = download_svhn(cfg.dataset, cfg.paths)
    prepared = prepare_svhn_yolo(cfg.dataset, cfg.paths, download)

    data_dict = build_ultralytics_data_dict(cfg.paths.processed_dir)
    model, train_summary = train_yolo(cfg.training, cfg.paths, data_dict, run_name=f"svhn_{mode}")

    evaluation = evaluate_on_test(
        model=model,
        test_images_dir=cfg.paths.processed_dir / "images" / "test",
        test_labels_dir=cfg.paths.processed_dir / "labels" / "test",
        conf=cfg.training.conf,
        iou_thr=cfg.training.iou,
        imgsz=cfg.training.imgsz,
    )

    save_eval_summary(evaluation, cfg.paths.metrics_dir / f"test_metrics_{mode}.json")

    summary = PipelineSummary(
        mode=mode,
        system=system,
        download=download,
        prepared=prepared,
        train=train_summary,
        evaluation=evaluation,
    )
    summary_path = cfg.paths.metrics_dir / f"pipeline_summary_{mode}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")

    return summary


def print_summary(summary: PipelineSummary) -> None:
    payload = summary.to_dict()
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    result = run_pipeline(mode="smoke")
    print_summary(result)
