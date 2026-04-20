from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from config import CombinedDatasetConfig, PathConfig
from roboflow_dataset import IMAGE_EXTENSIONS, RoboflowPreparedSummary
from svhn_convert import PreparedDatasetSummary


@dataclass(frozen=True)
class MergedDatasetSummary:
    train_images: int
    val_images: int
    test_images: int
    processed_root: Path

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["processed_root"] = str(data["processed_root"])
        return data


@dataclass(frozen=True)
class _MergeManifest:
    summary: MergedDatasetSummary
    svhn_manifest_mtime_ns: int
    roboflow_manifest_mtime_ns: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary.to_dict(),
            "svhn_manifest_mtime_ns": self.svhn_manifest_mtime_ns,
            "roboflow_manifest_mtime_ns": self.roboflow_manifest_mtime_ns,
        }


def _ensure_dirs(root: Path) -> None:
    for split_name in ("train", "val", "test"):
        (root / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split_name).mkdir(parents=True, exist_ok=True)


def _manifest_path(processed_root: Path) -> Path:
    return processed_root / ".combined_prepare_manifest.json"


def _source_manifest_mtime(path: Path) -> int:
    return path.stat().st_mtime_ns


def _build_manifest(
    summary: MergedDatasetSummary,
    svhn_root: Path,
    roboflow_root: Path,
) -> _MergeManifest:
    return _MergeManifest(
        summary=summary,
        svhn_manifest_mtime_ns=_source_manifest_mtime(svhn_root / ".svhn_prepare_manifest.json"),
        roboflow_manifest_mtime_ns=_source_manifest_mtime(
            roboflow_root / ".roboflow_prepare_manifest.json"
        ),
    )


def _read_manifest(manifest_file: Path) -> _MergeManifest | None:
    if not manifest_file.exists():
        return None
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        summary_data = data["summary"]
        summary = MergedDatasetSummary(
            train_images=int(summary_data["train_images"]),
            val_images=int(summary_data["val_images"]),
            test_images=int(summary_data["test_images"]),
            processed_root=Path(summary_data["processed_root"]),
        )
        return _MergeManifest(
            summary=summary,
            svhn_manifest_mtime_ns=int(data["svhn_manifest_mtime_ns"]),
            roboflow_manifest_mtime_ns=int(data["roboflow_manifest_mtime_ns"]),
        )
    except (KeyError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _count_images(images_dir: Path) -> int:
    image_paths: set[Path] = set()
    for ext in IMAGE_EXTENSIONS:
        image_paths.update(images_dir.glob(f"*{ext}"))
        image_paths.update(images_dir.glob(f"*{ext.upper()}"))
    return len(image_paths)


def _is_fresh(processed_root: Path, svhn_root: Path, roboflow_root: Path) -> MergedDatasetSummary | None:
    manifest = _read_manifest(_manifest_path(processed_root))
    if manifest is None:
        return None

    expected = _build_manifest(manifest.summary, svhn_root=svhn_root, roboflow_root=roboflow_root)
    if (
        manifest.svhn_manifest_mtime_ns != expected.svhn_manifest_mtime_ns
        or manifest.roboflow_manifest_mtime_ns != expected.roboflow_manifest_mtime_ns
    ):
        return None

    checks = (
        ("train", manifest.summary.train_images),
        ("val", manifest.summary.val_images),
        ("test", manifest.summary.test_images),
    )
    for split_name, expected_count in checks:
        images_dir = processed_root / "images" / split_name
        labels_dir = processed_root / "labels" / split_name
        if not images_dir.exists() or not labels_dir.exists():
            return None
        if _count_images(images_dir) != expected_count:
            return None
        if len(list(labels_dir.glob("*.txt"))) != expected_count:
            return None

    return manifest.summary


def _symlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def _iter_images(images_dir: Path) -> list[Path]:
    image_files: list[Path] = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(images_dir.glob(f"*{ext}"))
        image_files.extend(images_dir.glob(f"*{ext.upper()}"))
    return sorted(set(image_files))


def _resolve_split_dirs(source_root: Path, split_name: str) -> tuple[Path, Path]:
    nested_images_dir = source_root / split_name / "images"
    nested_labels_dir = source_root / split_name / "labels"
    if nested_images_dir.exists() and nested_labels_dir.exists():
        return nested_images_dir, nested_labels_dir

    flat_images_dir = source_root / "images" / split_name
    flat_labels_dir = source_root / "labels" / split_name
    return flat_images_dir, flat_labels_dir


def _copy_split(
    source_root: Path,
    source_prefix: str,
    source_split: str,
    output_root: Path,
    output_split: str,
) -> int:
    images_out = output_root / "images" / output_split
    labels_out = output_root / "labels" / output_split
    images_dir, labels_dir = _resolve_split_dirs(source_root, source_split)
    if not images_dir.exists() or not labels_dir.exists():
        return 0

    copied = 0
    for image_path in _iter_images(images_dir):
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label for image {image_path}")

        target_stem = f"{source_prefix}_{image_path.stem}"
        dst_image = images_out / f"{target_stem}{image_path.suffix.lower()}"
        dst_label = labels_out / f"{target_stem}.txt"

        _symlink_or_copy(image_path, dst_image)
        _symlink_or_copy(label_path, dst_label)
        copied += 1

    return copied


def build_combined_dataset(
    cfg: CombinedDatasetConfig,
    paths: PathConfig,
    svhn_summary: PreparedDatasetSummary,
    roboflow_summary: RoboflowPreparedSummary,
) -> MergedDatasetSummary:
    processed_root = cfg.processed_dir
    cached = _is_fresh(
        processed_root=processed_root,
        svhn_root=svhn_summary.processed_root,
        roboflow_root=roboflow_summary.dataset_root,
    )
    if cached is not None:
        return cached

    if processed_root.exists():
        shutil.rmtree(processed_root)
    _ensure_dirs(processed_root)

    train_n = 0
    val_n = 0
    test_n = 0

    if "svhn" in cfg.train_sources:
        train_n += _copy_split(
            source_root=svhn_summary.processed_root,
            source_prefix="svhn",
            source_split="train",
            output_root=processed_root,
            output_split="train",
        )
    if "roboflow" in cfg.train_sources:
        train_n += _copy_split(
            source_root=roboflow_summary.dataset_root,
            source_prefix="roboflow",
            source_split="train",
            output_root=processed_root,
            output_split="train",
        )

    if "svhn" in cfg.val_sources:
        val_n += _copy_split(
            source_root=svhn_summary.processed_root,
            source_prefix="svhn",
            source_split="val",
            output_root=processed_root,
            output_split="val",
        )
    if "roboflow" in cfg.val_sources:
        val_source_split = "valid" if (roboflow_summary.dataset_root / "valid").exists() else "val"
        val_n += _copy_split(
            source_root=roboflow_summary.dataset_root,
            source_prefix="roboflow",
            source_split=val_source_split,
            output_root=processed_root,
            output_split="val",
        )

    if cfg.keep_svhn_test:
        test_n += _copy_split(
            source_root=svhn_summary.processed_root,
            source_prefix="svhn",
            source_split="test",
            output_root=processed_root,
            output_split="test",
        )

    summary = MergedDatasetSummary(
        train_images=train_n,
        val_images=val_n,
        test_images=test_n,
        processed_root=processed_root,
    )
    manifest = _build_manifest(
        summary=summary,
        svhn_root=svhn_summary.processed_root,
        roboflow_root=roboflow_summary.dataset_root,
    )
    _manifest_path(processed_root).write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
