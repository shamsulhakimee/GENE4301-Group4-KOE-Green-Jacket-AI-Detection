"""
Download the labelled dataset from Roboflow in YOLO format.

Reads workspace/project/version from configs/dataset.yaml. The API key is taken
from the ROBOFLOW_API_KEY environment variable so it never ends up in git.

Usage (PowerShell):
    $env:ROBOFLOW_API_KEY = "your-key"
    python scripts/download_dataset.py [--version 2]
"""

import argparse
import os
import sys
from pathlib import Path

import yaml
from roboflow import Roboflow

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--version", type=int, help="Override the dataset version in the config")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    version = args.version or cfg["version"]
    out_dir = ROOT / cfg["download_dir"]
    if args.version:
        out_dir = out_dir.with_name(f"{cfg['project']}-v{version}")

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit("Set ROBOFLOW_API_KEY first (Roboflow > Settings > API Keys).")

    project = Roboflow(api_key=api_key).workspace(cfg["workspace"]).project(cfg["project"])
    dataset = project.version(version).download(cfg["export_format"], location=str(out_dir))
    print(f"\nDataset saved to: {dataset.location}")
    print(f"Point 'data:' in configs/train.yaml at: {Path(dataset.location, 'data.yaml').relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
