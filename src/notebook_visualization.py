from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from IPython.display import HTML, display
from IPython.display import Image as IPyImage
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


def display_image_if_exists(image_path: Path) -> None:
    if image_path.exists():
        display(IPyImage(filename=str(image_path)))
    else:
        print(f"Image not found: {image_path}")


def _tuning_rows(
    results_file: Path,
    metric_key: str,
    selected_params: tuple[str, ...],
) -> list[dict[str, Any]]:
    if not results_file.exists():
        return []

    with results_file.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]

    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        hyperparameters = record.get("hyperparameters", {})
        metric_value = record.get(metric_key)
        if not isinstance(metric_value, (int, float)):
            continue

        row: dict[str, Any] = {
            "trial_index": index,
            metric_key: float(metric_value),
        }
        for param in selected_params:
            value = hyperparameters.get(param)
            if isinstance(value, (int, float)):
                row[param] = float(value)
        rows.append(row)
    return rows


def render_tuning_top_trials(
    results_file: Path,
    metric_key: str,
    top_n: int = 10,
    selected_params: tuple[str, ...] = (
        "lr0",
        "lrf",
        "momentum",
        "weight_decay",
        "mosaic",
        "mixup",
    ),
) -> None:
    rows = _tuning_rows(
        results_file=results_file,
        metric_key=metric_key,
        selected_params=selected_params,
    )
    if not rows:
        print("No completed tuning iterations with the requested metric were found.")
        return

    top_rows = sorted(rows, key=lambda row: float(row[metric_key]), reverse=True)[:top_n]
    headers = ["Rank", "Metric", "Iteration"] + [
        param for param in selected_params if any(param in row for row in top_rows)
    ]

    html_parts = [
        "<table>",
        "<thead><tr>",
        *(f"<th>{header}</th>" for header in headers),
        "</tr></thead><tbody>",
    ]
    for rank, row in enumerate(top_rows, start=1):
        html_parts.extend(
            [
                "<tr>",
                f"<td>{rank}</td>",
                f"<td>{row[metric_key]:.5f}</td>",
                f"<td>{row['trial_index']}</td>",
            ]
        )
        for header in headers[3:]:
            value = row.get(header, "")
            if isinstance(value, float):
                html_parts.append(f"<td>{value:.5f}</td>")
            else:
                html_parts.append(f"<td>{value}</td>")
        html_parts.append("</tr>")
    html_parts.append("</tbody></table>")
    display(HTML("".join(html_parts)))


def plot_tuning_best_so_far(results_file: Path, metric_key: str) -> None:
    rows = _tuning_rows(results_file=results_file, metric_key=metric_key, selected_params=())
    if not rows:
        print("No completed tuning iterations with the requested metric were found.")
        return

    trial_indices = [row["trial_index"] for row in rows]
    metric_values = [float(row[metric_key]) for row in rows]
    best_so_far: list[float] = []
    current_best = float("-inf")
    for value in metric_values:
        current_best = max(current_best, value)
        best_so_far.append(current_best)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(trial_indices, metric_values, marker="o", linestyle="none", label="iteration metric")
    ax.plot(trial_indices, best_so_far, linewidth=2, label="best so far")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(metric_key)
    ax.set_title("Tuning Best-So-Far Metric")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.show()
    plt.close(fig)
