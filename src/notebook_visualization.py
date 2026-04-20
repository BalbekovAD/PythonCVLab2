from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from IPython.display import Image as IPyImage, display
from ultralytics import YOLO


def display_predictions_grid(
    model: YOLO,
    preview_items: list[Any],
    imgsz: int,
    conf: float,
    iou: float,
    set_name: str,
) -> None:
    print(f"===== {set_name.upper()} =====")

    if not preview_items:
        print("No predictions to preview for this set.")
        print("")
        return

    print(f"Previewing {len(preview_items)} image(s).")

    prediction_results = model.predict(
        source=[item.image_path for item in preview_items],
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        verbose=False,
        device=None,
    )

    columns = 3
    rows = max(1, math.ceil(len(prediction_results) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(15, 4 * rows), squeeze=False)
    flat_axes = list(axes.flat)

    for idx, (result, item) in enumerate(zip(prediction_results, preview_items, strict=True)):
        ax = flat_axes[idx]
        rendered = result.plot()
        ax.imshow(rendered[:, :, ::-1])
        predicted_number = item.predicted_number or "(no digits)"
        ax.set_title(f"{Path(item.image_path).name}: {predicted_number}")
        ax.axis("off")

    for ax in flat_axes[len(prediction_results):]:
        ax.axis("off")

    # Render inline PNG independent of the active matplotlib backend.
    plt.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    buffer.seek(0)
    display(IPyImage(data=buffer.getvalue()))

    plt.close(fig)
    print("")
