"""CLI entry point for the airport security system."""

from __future__ import annotations

import argparse
import shutil
import site
import subprocess
import sys
import zipfile
from pathlib import Path

import torch

from src.data_preprocessing.face_dataset import prepare_face_data
from src.data_preprocessing.voice_dataset import prepare_voice_data
from src.training.train_face import train_face_model
from src.training.train_voice import train_voice_model
from src.ui.dashboard import launch_dashboard
from tests.run_validation import run_all_tests
from utils.config import CONFIG, AppConfig
from utils.logger import get_logger


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse supported CLI arguments."""
    parser = argparse.ArgumentParser(description="Airport Security System")
    parser.add_argument("--mode", required=True, choices=("train_face", "train_voice", "train_all", "run", "test"), help="Execution mode.")
    parser.add_argument("--overwrite-data", action="store_true", help="Rebuild manifests and feature caches.")
    parser.add_argument("--port", type=int, help="Local browser dashboard port for --mode run.")
    return parser.parse_args()


def verify_cuda() -> tuple[bool, str]:
    """Return CUDA availability status and device description."""
    if not torch.cuda.is_available():
        return False, "torch.cuda.is_available() returned False."
    return True, torch.cuda.get_device_name(0)


def run_subprocess(command: list[str], cwd: Path) -> None:
    """Run a subprocess command and raise on failure."""
    LOGGER.info("Running command: %s", " ".join(command))
    subprocess.run(command, cwd=cwd, check=True)


def locate_kaggle_executable() -> str:
    """Locate the Kaggle CLI executable on systems where Scripts is not on PATH."""
    direct_match = shutil.which("kaggle")
    if direct_match:
        return direct_match
    user_scripts = Path(site.getusersitepackages()).parent / "Scripts" / "kaggle.exe"
    if user_scripts.exists():
        return str(user_scripts)
    raise FileNotFoundError("Kaggle CLI executable was not found. Install it with `python -m pip install kaggle`.")


def download_kaggle_dataset(dataset_slug: str, target_dir: Path) -> None:
    """Download a Kaggle dataset zip archive into the target directory."""
    target_dir.mkdir(parents=True, exist_ok=True)
    run_subprocess([locate_kaggle_executable(), "datasets", "download", "-d", dataset_slug, "-p", str(target_dir), "--force"], cwd=CONFIG.paths.root)


def extract_zip_archives(target_dir: Path) -> None:
    """Extract every zip archive inside a directory, then remove the archives."""
    for archive_path in target_dir.glob("*.zip"):
        LOGGER.info("Extracting %s", archive_path)
        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall(target_dir)
        archive_path.unlink(missing_ok=True)


def ensure_datasets_downloaded(config: AppConfig = CONFIG) -> None:
    """Download and extract all required Kaggle datasets."""
    for dataset_name, slug in config.datasets.kaggle_datasets.items():
        target_dir = getattr(config.paths, f"{dataset_name}_dir")
        download_kaggle_dataset(slug, target_dir)
        extract_zip_archives(target_dir)
        LOGGER.info("Dataset ready: %s -> %s", dataset_name, target_dir)


def ensure_models_exist(config: AppConfig = CONFIG) -> None:
    """Verify that both trained model checkpoints exist."""
    missing_paths = [path for path in (config.paths.face_model_path, config.paths.voice_model_path) if not path.exists()]
    if missing_paths:
        joined = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Missing model file(s): {joined}. Run `python main.py --mode train_all` first.")


def main() -> int:
    """Execute the selected CLI workflow."""
    config = CONFIG
    config.ensure_directories()
    args = parse_args()
    if args.port is not None:
        config = config.with_server_port(args.port)

    if args.mode == "train_face":
        prepare_face_data(config=config, overwrite=args.overwrite_data)
        train_face_model(config=config)
        return 0

    if args.mode == "train_voice":
        prepare_voice_data(config=config, overwrite=args.overwrite_data)
        train_voice_model(config=config)
        return 0

    if args.mode == "train_all":
        prepare_face_data(config=config, overwrite=args.overwrite_data)
        prepare_voice_data(config=config, overwrite=args.overwrite_data)
        train_face_model(config=config)
        train_voice_model(config=config)
        return 0

    if args.mode == "run":
        ensure_models_exist(config=config)
        return launch_dashboard(config=config, headless=False, auto_start=False)

    if args.mode == "test":
        ensure_models_exist(config=config)
        return 0 if run_all_tests(config=config) else 1

    raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
