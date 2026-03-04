from __future__ import annotations

import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
from tqdm import tqdm

from .config import DatasetConfig, PathConfig
from .svhn_download import DownloadSummary


@dataclass(frozen=True)
class BBox:
    label: int
    left: float
    top: float
    width: float
    height: float


@dataclass(frozen=True)
class ImageAnnotation:
    image_name: str
    boxes: list[BBox]


@dataclass(frozen=True)
class PreparedDatasetSummary:
    train_images: int
    val_images: int
    test_images: int
    processed_root: Path

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["processed_root"] = str(data["processed_root"])
        return data


def normalize_svhn_label(label_raw: int) -> int:
    return 0 if label_raw == 10 else label_raw


def _decode_name(h5_file: h5py.File, ref: h5py.Reference) -> str:
    data = np.array(h5_file[ref]).squeeze()
    if data.ndim == 0:
        return chr(int(data))
    return "".join(chr(int(c)) for c in data)


def _dataset_values(h5_file: h5py.File, ds: h5py.Dataset) -> list[float]:
    arr = np.array(ds)
    out: list[float] = []
    if arr.dtype == h5py.ref_dtype:
        for ref in arr.flatten():
            value = float(np.array(h5_file[ref]).squeeze())
            out.append(value)
    else:
        out.extend(float(v) for v in arr.flatten())
    return out


def _read_annotations(split_dir: Path) -> list[ImageAnnotation]:
    mat_path = split_dir / "digitStruct.mat"
    if not mat_path.exists():
        raise FileNotFoundError(f"Missing annotation file: {mat_path}")

    annotations: list[ImageAnnotation] = []
    with h5py.File(mat_path, "r") as h5_file:
        name_ds = h5_file["digitStruct/name"]
        bbox_ds = h5_file["digitStruct/bbox"]

        total = name_ds.shape[0]
        for idx in tqdm(range(total), desc=f"parse:{split_dir.name}"):
            name_ref = name_ds[idx][0]
            bbox_ref = bbox_ds[idx][0]
            image_name = _decode_name(h5_file, name_ref)

            bbox_group = h5_file[bbox_ref]
            lefts = _dataset_values(h5_file, bbox_group["left"])
            tops = _dataset_values(h5_file, bbox_group["top"])
            widths = _dataset_values(h5_file, bbox_group["width"])
            heights = _dataset_values(h5_file, bbox_group["height"])
            labels_raw = _dataset_values(h5_file, bbox_group["label"])

            if not (len(lefts) == len(tops) == len(widths) == len(heights) == len(labels_raw)):
                raise ValueError(f"Inconsistent bbox fields for {image_name}")

            boxes: list[BBox] = []
            for left, top, width, height, label_raw in zip(
                lefts,
                tops,
                widths,
                heights,
                labels_raw,
                strict=True,
            ):
                label = normalize_svhn_label(int(label_raw))
                boxes.append(BBox(label=label, left=left, top=top, width=width, height=height))

            annotations.append(ImageAnnotation(image_name=image_name, boxes=boxes))

    return annotations


def _ensure_dirs(root: Path) -> None:
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)


def _symlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def _to_yolo_line(box: BBox, image_w: int, image_h: int) -> str:
    x_center = (box.left + box.width / 2.0) / image_w
    y_center = (box.top + box.height / 2.0) / image_h
    width = box.width / image_w
    height = box.height / image_h

    x_center = min(max(x_center, 0.0), 1.0)
    y_center = min(max(y_center, 0.0), 1.0)
    width = min(max(width, 0.0), 1.0)
    height = min(max(height, 0.0), 1.0)

    return f"{box.label} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def _materialize_split(
    split_name: str,
    source_dir: Path,
    annotations: list[ImageAnnotation],
    processed_root: Path,
) -> int:
    images_out = processed_root / "images" / split_name
    labels_out = processed_root / "labels" / split_name

    for ann in tqdm(annotations, desc=f"build:{split_name}"):
        src_img = source_dir / ann.image_name
        if not src_img.exists():
            raise FileNotFoundError(f"Missing image: {src_img}")

        dst_img = images_out / ann.image_name
        _symlink_or_copy(src_img, dst_img)

        image = cv2.imread(str(src_img))
        if image is None:
            raise ValueError(f"Could not read image: {src_img}")
        image_h, image_w = image.shape[:2]

        label_path = labels_out / f"{Path(ann.image_name).stem}.txt"
        lines = [_to_yolo_line(box, image_w=image_w, image_h=image_h) for box in ann.boxes]
        label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return len(annotations)


def prepare_svhn_yolo(
    cfg: DatasetConfig,
    paths: PathConfig,
    download: DownloadSummary,
) -> PreparedDatasetSummary:
    processed_root = paths.processed_dir
    _ensure_dirs(processed_root)

    train_annotations = _read_annotations(download.train_dir)
    test_annotations = _read_annotations(download.test_dir)

    rng = random.Random(cfg.seed)
    indices = list(range(len(train_annotations)))
    rng.shuffle(indices)
    val_count = int(len(indices) * cfg.val_ratio)

    val_indices = set(indices[:val_count])
    train_split: list[ImageAnnotation] = []
    val_split: list[ImageAnnotation] = []

    for idx, ann in enumerate(train_annotations):
        if idx in val_indices:
            val_split.append(ann)
        else:
            train_split.append(ann)

    train_n = _materialize_split("train", download.train_dir, train_split, processed_root)
    val_n = _materialize_split("val", download.train_dir, val_split, processed_root)
    test_n = _materialize_split("test", download.test_dir, test_annotations, processed_root)

    return PreparedDatasetSummary(
        train_images=train_n,
        val_images=val_n,
        test_images=test_n,
        processed_root=processed_root,
    )
