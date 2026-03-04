from __future__ import annotations

from pathlib import Path

import pytest

from cvlab2.report import run_pipeline


@pytest.mark.smoke
def test_full_pipeline_smoke_epochs_one() -> None:
    summary = run_pipeline(mode="smoke")

    assert summary.mode == "smoke"
    assert summary.train.best_weights.exists()
    assert summary.train.last_weights.exists()
    assert summary.evaluation.map50 >= 0.0

    metrics_path = Path("artifacts/metrics/test_metrics_smoke.json")
    assert metrics_path.exists()
