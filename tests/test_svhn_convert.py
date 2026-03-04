from __future__ import annotations

from cvlab2.svhn_convert import BBox, _to_yolo_line, normalize_svhn_label


def test_to_yolo_line_in_range() -> None:
    box = BBox(label=3, left=10.0, top=20.0, width=30.0, height=40.0)
    line = _to_yolo_line(box, image_w=100, image_h=200)
    parts = line.split()
    assert parts[0] == "3"

    values = [float(v) for v in parts[1:]]
    assert len(values) == 4
    for value in values:
        assert 0.0 <= value <= 1.0


def test_to_yolo_line_clamps_values() -> None:
    box = BBox(label=1, left=-20.0, top=-10.0, width=250.0, height=400.0)
    line = _to_yolo_line(box, image_w=100, image_h=100)
    parts = line.split()
    values = [float(v) for v in parts[1:]]
    assert all(0.0 <= value <= 1.0 for value in values)


def test_normalize_svhn_label() -> None:
    assert normalize_svhn_label(10) == 0
    assert normalize_svhn_label(7) == 7
