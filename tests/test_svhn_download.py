from __future__ import annotations

import tarfile
from pathlib import Path

from cvlab2.svhn_download import _extract_tar, _is_valid_tar_gz


def _create_tiny_tar_gz(archive: Path, member_name: str, content: str) -> None:
    source = archive.parent / f"{member_name}.txt"
    source.write_text(content, encoding="utf-8")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname=f"{member_name}/{source.name}")


def test_is_valid_tar_gz_detects_truncated_file(tmp_path: Path) -> None:
    archive = tmp_path / "sample.tar.gz"
    _create_tiny_tar_gz(archive, "sample", "ok")
    assert _is_valid_tar_gz(archive)

    data = archive.read_bytes()
    archive.write_bytes(data[: max(1, len(data) // 3)])
    assert not _is_valid_tar_gz(archive)


def test_extract_tar_uses_per_archive_markers(tmp_path: Path) -> None:
    train_archive = tmp_path / "train.tar.gz"
    test_archive = tmp_path / "test.tar.gz"
    _create_tiny_tar_gz(train_archive, "train", "train-content")
    _create_tiny_tar_gz(test_archive, "test", "test-content")

    _extract_tar(train_archive, tmp_path)
    _extract_tar(test_archive, tmp_path)

    assert (tmp_path / "train" / "train.txt").exists()
    assert (tmp_path / "test" / "test.txt").exists()
    assert (tmp_path / ".extracted_train").exists()
    assert (tmp_path / ".extracted_test").exists()
