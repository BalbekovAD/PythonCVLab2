from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RemovalTarget:
    path: Path
    reason: str


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _iter_targets(root: Path) -> list[RemovalTarget]:
    targets: list[RemovalTarget] = []

    dir_targets = (
        ("data/raw", "downloaded raw datasets and extraction markers"),
        ("data/processed", "generated YOLO datasets and manifests"),
        ("artifacts/runs", "training runs, plots, and checkpoints"),
        ("artifacts/notebooks", "exported notebook artifacts"),
        ("runs", "Ultralytics default run directory"),
    )
    for relative_path, reason in dir_targets:
        targets.append(RemovalTarget(path=root / relative_path, reason=reason))

    file_patterns = (
        ("artifacts/metrics/*", "generated metrics and summaries"),
        ("notebooks/*.pt", "downloaded YOLO base weights"),
        ("**/__pycache__", "Python bytecode cache"),
        ("**/.ipynb_checkpoints", "Jupyter notebook checkpoints"),
    )
    for pattern, reason in file_patterns:
        for path in root.glob(pattern):
            targets.append(RemovalTarget(path=path, reason=reason))

    seen: set[Path] = set()
    unique_targets: list[RemovalTarget] = []
    for target in sorted(targets, key=lambda item: str(item.path)):
        resolved = target.path.resolve(strict=False)
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_targets.append(target)

    pruned_targets: list[RemovalTarget] = []
    selected_roots: list[Path] = []
    for target in sorted(unique_targets, key=lambda item: (len(item.path.parts), str(item.path))):
        resolved = target.path.resolve(strict=False)
        if any(_is_relative_to(resolved, existing_root) for existing_root in selected_roots):
            continue
        pruned_targets.append(target)
        selected_roots.append(resolved)
    return pruned_targets


def _path_size_bytes(path: Path) -> int:
    if not path.exists() and not path.is_symlink():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return path.lstat().st_size
        except OSError:
            return 0

    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file() or child.is_symlink():
                total += child.lstat().st_size
        except OSError:
            continue
    return total


def _format_size(num_bytes: int) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{num_bytes} B"


def _remove_path(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Remove downloaded datasets, generated artifacts, checkpoints, and local caches "
            "from this repository."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show what would be removed without deleting anything",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = _repo_root()
    targets = _iter_targets(root)

    existing_targets = [
        target for target in targets if target.path.exists() or target.path.is_symlink()
    ]
    if not existing_targets:
        print("Nothing to clean.")
        return 0

    total_bytes = 0
    action = "Would remove" if args.dry_run else "Removing"
    for target in existing_targets:
        if not _is_relative_to(target.path, root):
            raise RuntimeError(f"Refusing to delete path outside repository root: {target.path}")
        size_bytes = _path_size_bytes(target.path)
        total_bytes += size_bytes
        relative_path = target.path.resolve(strict=False).relative_to(root.resolve())
        print(f"{action}: {relative_path} [{target.reason}] ({_format_size(size_bytes)})")
        if not args.dry_run:
            _remove_path(target.path)

    summary_action = "Would free" if args.dry_run else "Freed"
    print(f"{summary_action}: {_format_size(total_bytes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
