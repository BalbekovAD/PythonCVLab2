from __future__ import annotations

import torch

from cvlab2.eval_metrics import _box_iou, _match_stats


def test_box_iou_identity() -> None:
    box = torch.tensor([[0.0, 0.0, 10.0, 10.0]], dtype=torch.float32)
    iou = _box_iou(box, box)
    assert iou.shape == (1, 1)
    assert float(iou[0, 0]) == 1.0


def test_box_iou_no_overlap() -> None:
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0]], dtype=torch.float32)
    b = torch.tensor([[20.0, 20.0, 30.0, 30.0]], dtype=torch.float32)
    iou = _box_iou(a, b)
    assert float(iou[0, 0]) == 0.0


def test_match_stats_simple_case() -> None:
    pred_boxes = torch.tensor(
        [[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]],
        dtype=torch.float32,
    )
    pred_labels = torch.tensor([1, 1], dtype=torch.int64)
    gt_boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]], dtype=torch.float32)
    gt_labels = torch.tensor([1], dtype=torch.int64)

    tp, fp, fn, ious = _match_stats(pred_boxes, pred_labels, gt_boxes, gt_labels, iou_thr=0.5)
    assert tp == 1
    assert fp == 1
    assert fn == 0
    assert len(ious) == 1
