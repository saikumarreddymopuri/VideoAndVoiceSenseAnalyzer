"""Face dataset preparation utilities for FER2013 and CK+."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, WeightedRandomSampler
from tqdm import tqdm
from transformers import AutoImageProcessor

from utils.config import CONFIG, AppConfig
from utils.logger import get_logger


LOGGER = get_logger(__name__)
FACE_LABEL_ALIASES = {
    "anger": "Angry",
    "angry": "Angry",
    "disgust": "Disgust",
    "fear": "Fear",
    "fearful": "Fear",
    "happy": "Happy",
    "neutral": "Neutral",
    "sad": "Sad",
    "surprise": "Surprise",
    "surprised": "Surprise",
}


def set_random_seed(seed: int) -> None:
    """Set deterministic seeds for dataset shuffling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_label_to_index(config: AppConfig = CONFIG) -> Dict[str, int]:
    """Create a name-to-index mapping for emotion classes."""
    return {label: index for index, label in enumerate(config.datasets.emotions)}


def canonicalize_face_label(label: str) -> str:
    """Normalize a face-model label into the project's canonical emotion names."""
    normalized = label.strip().lower()
    if normalized not in FACE_LABEL_ALIASES:
        raise KeyError(f"Unsupported face emotion label: {label}")
    return FACE_LABEL_ALIASES[normalized]


def get_face_processor_source(config: AppConfig = CONFIG) -> str | Path:
    """Return the best available processor source for the face model."""
    if (config.paths.face_bundle_dir / "preprocessor_config.json").exists():
        return config.paths.face_bundle_dir
    return config.face.pretrained_model_id


def get_face_processor(config: AppConfig = CONFIG) -> AutoImageProcessor:
    """Load the processor used for the pretrained face emotion model."""
    source = get_face_processor_source(config=config)
    local_files_only = isinstance(source, Path)
    return AutoImageProcessor.from_pretrained(source, local_files_only=local_files_only)


def prepare_face_pixel_values(image_rgb: np.ndarray, processor: AutoImageProcessor) -> torch.Tensor:
    """Convert an RGB face image into model-ready pixel values."""
    processed = processor(images=image_rgb, return_tensors="pt")
    return processed["pixel_values"].squeeze(0)


def find_fer_csv(fer_dir: Path) -> Optional[Path]:
    """Locate the FER2013 CSV file inside the dataset directory."""
    csv_candidates = list(fer_dir.rglob("*.csv"))
    if not csv_candidates:
        return None
    return csv_candidates[0]


def export_fer2013_images(config: AppConfig = CONFIG, overwrite: bool = False) -> pd.DataFrame:
    """Export FER2013 pixel strings into PNG files for uniform image handling."""
    fer_csv = find_fer_csv(config.paths.fer_dir)
    if fer_csv is None:
        raise FileNotFoundError(f"No FER2013 CSV found under {config.paths.fer_dir}.")
    export_root = config.paths.fer_dir / "processed_images"
    export_root.mkdir(parents=True, exist_ok=True)
    label_to_index = build_label_to_index(config)
    dataframe = pd.read_csv(fer_csv)
    records: List[dict] = []

    LOGGER.info("Exporting FER2013 images from %s", fer_csv)
    for row_index, row in tqdm(dataframe.iterrows(), total=len(dataframe), desc="FER2013 export"):
        label_name = config.datasets.fer_label_map[int(row["emotion"])]
        label_dir = export_root / label_name
        label_dir.mkdir(parents=True, exist_ok=True)
        image_path = label_dir / f"fer_{row_index:06d}.png"
        if overwrite or not image_path.exists():
            pixel_values = np.fromstring(row["pixels"], dtype=np.uint8, sep=" ").reshape(48, 48)
            cv2.imwrite(str(image_path), pixel_values)
        records.append(
            {
                "image_path": str(image_path),
                "label_name": label_name,
                "label_idx": label_to_index[label_name],
                "source": "FER2013",
            }
        )
    return pd.DataFrame(records)


def collect_fer2013_images(config: AppConfig = CONFIG) -> pd.DataFrame:
    """Collect FER2013 images from the common train/test folder layout."""
    label_to_index = build_label_to_index(config)
    label_aliases = {
        "angry": "Angry",
        "disgust": "Disgust",
        "fear": "Fear",
        "happy": "Happy",
        "sad": "Sad",
        "surprise": "Surprise",
        "neutral": "Neutral",
    }
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp"}
    records: List[dict] = []
    image_paths = [path for path in config.paths.fer_dir.rglob("*") if path.suffix.lower() in image_extensions]
    for image_path in tqdm(image_paths, desc="FER2013 collect"):
        folder_name = image_path.parent.name.lower()
        label_name = label_aliases.get(folder_name)
        if label_name is None:
            continue
        records.append(
            {
                "image_path": str(image_path),
                "label_name": label_name,
                "label_idx": label_to_index[label_name],
                "source": "FER2013",
            }
        )
    if not records:
        raise FileNotFoundError(f"No FER2013 images found under {config.paths.fer_dir}.")
    return pd.DataFrame(records)


def _infer_ckplus_label_from_path(path: Path, config: AppConfig = CONFIG) -> Optional[str]:
    """Infer the CK+ label by scanning folder names in the image path."""
    normalized_parts = [part.lower() for part in path.parts]
    for part in reversed(normalized_parts):
        if part in config.datasets.ckplus_label_map:
            return config.datasets.ckplus_label_map[part]
    stem_tokens = path.stem.lower().replace("-", "_").split("_")
    for token in stem_tokens:
        if token in config.datasets.ckplus_label_map:
            return config.datasets.ckplus_label_map[token]
    return None


def collect_ckplus_images(config: AppConfig = CONFIG) -> pd.DataFrame:
    """Collect CK+ image files and map them to unified emotion labels."""
    label_to_index = build_label_to_index(config)
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp"}
    ck_root = config.paths.ckplus_dir / "CK+48" if (config.paths.ckplus_dir / "CK+48").exists() else config.paths.ckplus_dir
    image_paths = [path for path in ck_root.rglob("*") if path.suffix.lower() in image_extensions]
    records: List[dict] = []

    LOGGER.info("Collecting CK+ images from %s", ck_root)
    for image_path in tqdm(image_paths, desc="CK+ collect"):
        label_name = _infer_ckplus_label_from_path(image_path, config)
        if label_name is None:
            continue
        records.append(
            {
                "image_path": str(image_path),
                "label_name": label_name,
                "label_idx": label_to_index[label_name],
                "source": "CK+",
            }
        )
    if not records:
        raise FileNotFoundError(
            "CK+ images were not found or labels could not be inferred. "
            "Verify the extracted folder structure under data/ckplus."
        )
    return pd.DataFrame(records)


def stratified_split(dataframe: pd.DataFrame, config: AppConfig = CONFIG) -> pd.DataFrame:
    """Create 70/15/15 train, validation, and test splits."""
    set_random_seed(config.face.random_seed)
    train_df, temp_df = train_test_split(
        dataframe,
        train_size=config.face.train_ratio,
        stratify=dataframe["label_idx"],
        random_state=config.face.random_seed,
    )
    relative_val_ratio = config.face.val_ratio / (config.face.val_ratio + config.face.test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=relative_val_ratio,
        stratify=temp_df["label_idx"],
        random_state=config.face.random_seed,
    )
    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")
    return pd.concat([train_df, val_df, test_df], ignore_index=True)


def build_face_manifest(config: AppConfig = CONFIG, overwrite: bool = False) -> pd.DataFrame:
    """Generate the merged face manifest from FER2013 and CK+."""
    config.ensure_directories()
    if config.paths.face_manifest_path.exists() and not overwrite:
        manifest = pd.read_csv(config.paths.face_manifest_path)
        LOGGER.info("Loaded existing face manifest from %s", config.paths.face_manifest_path)
        return manifest

    fer_csv = find_fer_csv(config.paths.fer_dir)
    fer_df = export_fer2013_images(config=config, overwrite=overwrite) if fer_csv else collect_fer2013_images(config=config)
    ck_df = collect_ckplus_images(config=config)
    merged = pd.concat([fer_df, ck_df], ignore_index=True)
    manifest = stratified_split(merged, config=config)
    manifest.to_csv(config.paths.face_manifest_path, index=False)
    LOGGER.info("Saved face manifest with %d records to %s", len(manifest), config.paths.face_manifest_path)
    return manifest


def summarize_face_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Summarize merged face dataset counts by source, split, and label."""
    summary = (
        manifest.groupby(["source", "split", "label_name"])
        .size()
        .reset_index(name="count")
        .sort_values(["source", "split", "label_name"])
    )
    LOGGER.info("Face dataset summary:\n%s", summary.to_string(index=False))
    return summary


def get_face_transforms(train: bool, config: AppConfig = CONFIG) -> A.Compose:
    """Return face preprocessing and augmentation transforms."""
    common_transforms: List[A.BasicTransform] = [A.Resize(config.face.image_size, config.face.image_size)]
    if train:
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
                A.RandomBrightnessContrast(p=0.4),
                A.GaussNoise(p=0.3),
                A.CoarseDropout(
                    max_holes=6,
                    max_height=32,
                    max_width=32,
                    min_holes=1,
                    min_height=8,
                    min_width=8,
                    fill_value=0,
                    p=0.3,
                ),
                *common_transforms,
            ]
        )
    return A.Compose(common_transforms)


class FaceEmotionDataset(Dataset):
    """Torch dataset for the merged face emotion images."""

    def __init__(self, manifest: pd.DataFrame, split: str, train: bool, config: AppConfig = CONFIG) -> None:
        """Initialize the dataset from a manifest subset."""
        self.manifest = manifest.loc[manifest["split"] == split].reset_index(drop=True).copy()
        self.transform = get_face_transforms(train=train, config=config)
        self.processor = get_face_processor(config=config)

    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.manifest)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, str]:
        """Load and transform one image sample."""
        row = self.manifest.iloc[index]
        image = cv2.imread(str(row["image_path"]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {row['image_path']}")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        transformed = self.transform(image=image_rgb)
        pixel_values = prepare_face_pixel_values(transformed["image"], processor=self.processor)
        return pixel_values, int(row["label_idx"]), str(row["image_path"])


def create_weighted_sampler(manifest: pd.DataFrame, split: str = "train") -> WeightedRandomSampler:
    """Create a weighted sampler to mitigate class imbalance."""
    subset = manifest.loc[manifest["split"] == split].reset_index(drop=True)
    class_counts = subset["label_idx"].value_counts().sort_index()
    class_weights = 1.0 / class_counts
    sample_weights = subset["label_idx"].map(class_weights).astype(np.float32).tolist()
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)


def prepare_face_data(config: AppConfig = CONFIG, overwrite: bool = False) -> pd.DataFrame:
    """Prepare the merged face dataset and log summary statistics."""
    manifest = build_face_manifest(config=config, overwrite=overwrite)
    summarize_face_manifest(manifest)
    return manifest
