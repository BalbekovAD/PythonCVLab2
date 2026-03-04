from __future__ import annotations

import tarfile
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .config import DatasetConfig, PathConfig


@dataclass(frozen=True)
class DownloadSummary:
    train_archive: Path
    test_archive: Path
    train_dir: Path
    test_dir: Path

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("train_archive", "test_archive", "train_dir", "test_dir"):
            data[key] = str(data[key])
        return data


class _ProgressBar:
    def __init__(self, total: int) -> None:
        self.pbar = tqdm(total=total, unit="B", unit_scale=True, desc="download")

    def __call__(self, block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0 and self.pbar.total != total_size:
            self.pbar.total = total_size
        downloaded = block_num * block_size
        self.pbar.update(max(0, downloaded - self.pbar.n))

    def close(self) -> None:
        self.pbar.close()


def _archive_tag(archive: Path) -> str:
    if archive.name.endswith(".tar.gz"):
        return archive.name[: -len(".tar.gz")]
    return archive.stem


def _is_valid_tar_gz(archive: Path) -> bool:
    if not archive.exists():
        return False
    try:
        with tarfile.open(archive, "r:gz") as tar:
            tar.getmembers()
        return True
    except (tarfile.TarError, EOFError, OSError):
        return False


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if _is_valid_tar_gz(target):
        return

    if target.exists():
        target.unlink()

    tmp_target = target.with_suffix(target.suffix + ".part")
    if tmp_target.exists():
        tmp_target.unlink()

    hook = _ProgressBar(total=0)
    try:
        urllib.request.urlretrieve(url, tmp_target, reporthook=hook)
    finally:
        hook.close()

    if not _is_valid_tar_gz(tmp_target):
        tmp_target.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded archive is corrupted: {tmp_target}")

    tmp_target.replace(target)


def _extract_tar(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / f".extracted_{_archive_tag(archive)}"
    if marker.exists():
        return
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in tqdm(members, desc=f"extract:{archive.name}"):
            tar.extract(member, path=out_dir, filter="data")
    marker.write_text("ok", encoding="utf-8")


def download_svhn(cfg: DatasetConfig, paths: PathConfig) -> DownloadSummary:
    raw_dir = paths.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_archive = raw_dir / "train.tar.gz"
    test_archive = raw_dir / "test.tar.gz"

    _download(cfg.train_url, train_archive)
    _download(cfg.test_url, test_archive)

    _extract_tar(train_archive, raw_dir)
    _extract_tar(test_archive, raw_dir)

    train_dir = raw_dir / "train"
    test_dir = raw_dir / "test"
    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            "SVHN extraction failed: expected 'train' and 'test' folders in raw dir"
        )

    return DownloadSummary(
        train_archive=train_archive,
        test_archive=test_archive,
        train_dir=train_dir,
        test_dir=test_dir,
    )
