from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cvlab2.report import print_summary, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv11 SVHN lab runner")
    parser.add_argument("--mode", choices=["full", "smoke"], default="smoke")
    args = parser.parse_args()
    summary = run_pipeline(mode=args.mode)
    print_summary(summary)


if __name__ == "__main__":
    main()
