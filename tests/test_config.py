from __future__ import annotations

from cvlab2.config import build_lab_config


def test_smoke_differs_from_full_only_by_epochs() -> None:
    full = build_lab_config(mode="full")
    smoke = build_lab_config(mode="smoke")

    assert smoke.training.epochs == 1
    assert full.training.epochs == 25

    assert smoke.training.model_name == full.training.model_name
    assert smoke.training.imgsz == full.training.imgsz
    assert smoke.training.batch == full.training.batch
    assert smoke.training.device == full.training.device
    assert smoke.training.workers == full.training.workers
    assert smoke.training.patience == full.training.patience
    assert smoke.dataset == full.dataset
    assert smoke.paths == full.paths
