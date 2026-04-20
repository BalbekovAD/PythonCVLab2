from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from roboflow import Roboflow
from ultralytics.utils import YAML

from config import PathConfig, RoboflowDatasetConfig

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class RoboflowPreparedSummary:
    extracted_root: Path
    dataset_root: Path
    train_images: int
    val_images: int
    test_images: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("extracted_root", "dataset_root"):
            data[key] = str(data[key])
        return data


@dataclass(frozen=True)
class _PrepareManifest:
    summary: RoboflowPreparedSummary
    workspace: str
    project: str
    version: int
    model_format: str
    data_yaml_mtime_ns: int
    data_yaml_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary.to_dict(),
            "workspace": self.workspace,
            "project": self.project,
            "version": self.version,
            "model_format": self.model_format,
            "data_yaml_mtime_ns": self.data_yaml_mtime_ns,
            "data_yaml_size": self.data_yaml_size,
        }


def _expected_names() -> list[str]:
    return [str(i) for i in range(10)]


def _iter_image_files(images_dir: Path) -> list[Path]:
    files: list[Path] = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(images_dir.glob(f"*{ext}"))
        files.extend(images_dir.glob(f"*{ext.upper()}"))
    return sorted(set(files))


def _count_images(split_dir: Path) -> int:
    return len(_iter_image_files(split_dir / "images"))


def _manifest_path(dataset_root: Path) -> Path:
    return dataset_root / ".roboflow_prepare_manifest.json"


def _find_dataset_root(extracted_root: Path) -> Path:
    if (extracted_root / "data.yaml").exists():
        return extracted_root

    candidates = sorted(path.parent for path in extracted_root.rglob("data.yaml"))
    if not candidates:
        raise FileNotFoundError(
            f"Could not find Roboflow YOLO dataset root under {extracted_root}"
        )
    return candidates[0]


def _read_names(dataset_root: Path) -> list[str]:
    data = YAML.load(dataset_root / "data.yaml")
    names_raw = data.get("names")
    if isinstance(names_raw, dict):
        return [str(names_raw[idx]) for idx in sorted(names_raw, key=lambda item: int(item))]
    if isinstance(names_raw, list):
        return [str(item) for item in names_raw]
    raise ValueError("Roboflow data.yaml does not contain a supported 'names' entry")


def _validate_dataset_layout(dataset_root: Path) -> None:
    names = _read_names(dataset_root)
    if names != _expected_names():
        raise ValueError(
            f"Roboflow classes mismatch: expected {_expected_names()}, got {names}"
        )

    for split_name in ("train", "valid", "test"):
        split_dir = dataset_root / split_name
        if split_name == "test" and not split_dir.exists():
            continue
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing Roboflow split directory: {split_dir}")
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        if not images_dir.exists() or not labels_dir.exists():
            raise FileNotFoundError(
                f"Expected images/ and labels/ inside Roboflow split: {split_dir}"
            )


def _build_summary(dataset_root: Path) -> RoboflowPreparedSummary:
    valid_or_val = "valid" if (dataset_root / "valid").exists() else "val"
    return RoboflowPreparedSummary(
        extracted_root=dataset_root,
        dataset_root=dataset_root,
        train_images=_count_images(dataset_root / "train"),
        val_images=_count_images(dataset_root / valid_or_val),
        test_images=_count_images(dataset_root / "test") if (dataset_root / "test").exists() else 0,
    )


def _build_manifest(
    cfg: RoboflowDatasetConfig,
    summary: RoboflowPreparedSummary,
) -> _PrepareManifest:
    data_yaml = summary.dataset_root / "data.yaml"
    data_yaml_stat = data_yaml.stat()
    return _PrepareManifest(
        summary=summary,
        workspace=cfg.workspace,
        project=cfg.project,
        version=cfg.version,
        model_format=cfg.model_format,
        data_yaml_mtime_ns=data_yaml_stat.st_mtime_ns,
        data_yaml_size=data_yaml_stat.st_size,
    )


def _read_manifest(manifest_file: Path) -> _PrepareManifest | None:
    if not manifest_file.exists():
        return None
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        summary_data = data["summary"]
        summary = RoboflowPreparedSummary(
            extracted_root=Path(summary_data["extracted_root"]),
            dataset_root=Path(summary_data["dataset_root"]),
            train_images=int(summary_data["train_images"]),
            val_images=int(summary_data["val_images"]),
            test_images=int(summary_data["test_images"]),
        )
        return _PrepareManifest(
            summary=summary,
            workspace=str(data["workspace"]),
            project=str(data["project"]),
            version=int(data["version"]),
            model_format=str(data["model_format"]),
            data_yaml_mtime_ns=int(data["data_yaml_mtime_ns"]),
            data_yaml_size=int(data["data_yaml_size"]),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _is_fresh(cfg: RoboflowDatasetConfig, dataset_root: Path) -> RoboflowPreparedSummary | None:
    manifest = _read_manifest(_manifest_path(dataset_root))
    if manifest is None:
        return None
    if (
        manifest.workspace != cfg.workspace
        or manifest.project != cfg.project
        or manifest.version != cfg.version
        or manifest.model_format != cfg.model_format
    ):
        return None

    data_yaml = dataset_root / "data.yaml"
    if not data_yaml.exists():
        return None
    data_yaml_stat = data_yaml.stat()
    if (
        manifest.data_yaml_mtime_ns != data_yaml_stat.st_mtime_ns
        or manifest.data_yaml_size != data_yaml_stat.st_size
    ):
        return None

    _validate_dataset_layout(dataset_root)
    summary = _build_summary(dataset_root)
    checks = (
        ("train", summary.train_images),
        ("valid" if (dataset_root / "valid").exists() else "val", summary.val_images),
        ("test", summary.test_images),
    )
    for split_name, expected_count in checks:
        split_dir = dataset_root / split_name
        if expected_count == 0 and not split_dir.exists():
            continue
        if not split_dir.exists():
            return None
        if _count_images(split_dir) != expected_count:
            return None
        if len(list((split_dir / "labels").glob("*.txt"))) != expected_count:
            return None

    return summary


def _download_with_sdk(cfg: RoboflowDatasetConfig) -> Path:
    rf = Roboflow(api_key=cfg.api_key)
    project = rf.workspace(cfg.workspace).project(cfg.project)
    version = project.version(cfg.version)
    dataset = version.download(
        cfg.model_format,
        location=str(cfg.raw_extract_dir),
        overwrite=True,
    )
    return Path(dataset.location)


def prepare_roboflow_yolo(
    cfg: RoboflowDatasetConfig,
    paths: PathConfig,
) -> RoboflowPreparedSummary:
    del paths

    dataset_root = cfg.raw_extract_dir
    cached = _is_fresh(cfg=cfg, dataset_root=dataset_root)
    if cached is not None:
        return cached

    dataset_root = _download_with_sdk(cfg)
    dataset_root = _find_dataset_root(dataset_root)
    _validate_dataset_layout(dataset_root)
    summary = _build_summary(dataset_root)

    manifest = _build_manifest(cfg=cfg, summary=summary)
    _manifest_path(dataset_root).write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
