"""Voice dataset preparation and feature extraction utilities."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import pandas as pd
import torch
from audiomentations import AddGaussianNoise, Compose, PitchShift, Shift, TimeStretch
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoFeatureExtractor

from utils.config import CONFIG, AppConfig
from utils.logger import get_logger


LOGGER = get_logger(__name__)
VOICE_LABEL_ALIASES = {
    "anger": "Angry",
    "angry": "Angry",
    "calm": "Neutral",
    "disgust": "Disgust",
    "fear": "Fear",
    "fearful": "Fear",
    "happy": "Happy",
    "happiness": "Happy",
    "neutral": "Neutral",
    "ps": "Surprise",
    "sad": "Sad",
    "sadness": "Sad",
    "surprise": "Surprise",
    "surprised": "Surprise",
}


def set_random_seed(seed: int) -> None:
    """Set deterministic random seeds for preprocessing."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_label_to_index(config: AppConfig = CONFIG) -> Dict[str, int]:
    """Create a label-to-index mapping."""
    return {label: index for index, label in enumerate(config.datasets.emotions)}


def canonicalize_voice_label(label: str) -> str:
    """Normalize a voice-model label into the project's canonical emotion names."""
    normalized = label.strip().lower()
    if normalized not in VOICE_LABEL_ALIASES:
        raise KeyError(f"Unsupported voice emotion label: {label}")
    return VOICE_LABEL_ALIASES[normalized]


def get_voice_window_samples(config: AppConfig = CONFIG, sample_rate: Optional[int] = None) -> int:
    """Return the fixed audio-window size for the requested sample rate."""
    runtime_sample_rate = sample_rate if sample_rate is not None else config.voice.sample_rate
    return runtime_sample_rate * config.voice.audio_duration_seconds


def pad_or_trim_audio(audio: np.ndarray, target_samples: int) -> np.ndarray:
    """Pad or trim audio to a fixed number of samples."""
    if len(audio) > target_samples:
        return audio[:target_samples]
    if len(audio) < target_samples:
        return np.pad(audio, (0, target_samples - len(audio)))
    return audio


def load_audio_fixed(audio_path: Path, config: AppConfig = CONFIG, sample_rate: Optional[int] = None) -> np.ndarray:
    """Load audio at the project sample rate and fixed duration."""
    runtime_sample_rate = sample_rate if sample_rate is not None else config.voice.sample_rate
    audio, _ = librosa.load(audio_path, sr=runtime_sample_rate, mono=True)
    return pad_or_trim_audio(audio.astype(np.float32), get_voice_window_samples(config=config, sample_rate=runtime_sample_rate))


def get_voice_feature_extractor_source(config: AppConfig = CONFIG) -> str | Path:
    """Return the best available source for the pretrained voice feature extractor."""
    if (config.paths.voice_bundle_dir / "preprocessor_config.json").exists():
        return config.paths.voice_bundle_dir
    return config.voice.pretrained_model_id


def get_voice_feature_extractor(config: AppConfig = CONFIG) -> AutoFeatureExtractor:
    """Load the feature extractor used for the pretrained voice emotion model."""
    source = get_voice_feature_extractor_source(config=config)
    local_files_only = isinstance(source, Path)
    return AutoFeatureExtractor.from_pretrained(source, local_files_only=local_files_only)


def prepare_voice_model_inputs(
    audio: np.ndarray,
    feature_extractor: AutoFeatureExtractor,
    config: AppConfig = CONFIG,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a waveform into model-ready input values and attention mask."""
    processed = feature_extractor(
        audio,
        sampling_rate=config.voice.sample_rate,
        max_length=get_voice_window_samples(config=config),
        truncation=True,
        padding="max_length",
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_values = processed["input_values"].squeeze(0)
    attention_mask = processed["attention_mask"].squeeze(0)
    return input_values, attention_mask


def fix_feature_frames(feature: np.ndarray, target_frames: int) -> np.ndarray:
    """Pad or trim a feature matrix to a fixed number of frames."""
    if feature.shape[1] > target_frames:
        return feature[:, :target_frames]
    if feature.shape[1] < target_frames:
        return np.pad(feature, ((0, 0), (0, target_frames - feature.shape[1])))
    return feature


def extract_feature_tensor(audio: np.ndarray, config: AppConfig = CONFIG) -> np.ndarray:
    """Extract time-aligned audio features and return a frame-major tensor."""
    n_fft = 2048
    hop_length = 512
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=config.voice.sample_rate,
        n_mfcc=config.voice.mfcc_count,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(
            y=audio,
            sr=config.voice.sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=config.voice.mel_bins,
        ),
        ref=np.max,
    )
    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=config.voice.sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_chroma=config.voice.chroma_bins,
    )
    spectral_contrast = librosa.feature.spectral_contrast(
        y=audio,
        sr=config.voice.sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_bands=config.voice.spectral_contrast_bins - 1,
    )
    zcr = librosa.feature.zero_crossing_rate(y=audio, hop_length=hop_length)
    rms = librosa.feature.rms(y=audio, hop_length=hop_length)
    feature_blocks = [mfcc, mfcc_delta, mfcc_delta2, mel, chroma, spectral_contrast, zcr, rms]
    aligned_blocks = [fix_feature_frames(block, config.voice.fixed_frames) for block in feature_blocks]
    concatenated = np.concatenate(aligned_blocks, axis=0).T.astype(np.float32)
    mean = concatenated.mean(axis=0, keepdims=True)
    std = concatenated.std(axis=0, keepdims=True) + 1e-6
    return (concatenated - mean) / std


def get_waveform_augmenter() -> Compose:
    """Create the waveform augmentation pipeline for training."""
    return Compose(
        [
            AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=0.4),
            TimeStretch(min_rate=0.85, max_rate=1.15, p=0.3),
            PitchShift(min_semitones=-2, max_semitones=2, p=0.3),
            Shift(min_shift=-0.15, max_shift=0.15, p=0.3),
        ]
    )


def collect_ravdess_records(config: AppConfig = CONFIG) -> pd.DataFrame:
    """Collect RAVDESS WAV files and map them to unified labels."""
    label_to_index = build_label_to_index(config)
    actor_dirs = sorted(config.paths.ravdess_dir.glob("Actor_*"))
    wav_files = [wav_path for actor_dir in actor_dirs for wav_path in actor_dir.glob("*.wav")] if actor_dirs else list(config.paths.ravdess_dir.rglob("*.wav"))
    records: List[dict] = []
    for wav_path in tqdm(wav_files, desc="RAVDESS collect"):
        parts = wav_path.stem.split("-")
        if len(parts) < 7:
            continue
        emotion_code = parts[2]
        speaker_id = f"ravdess_actor_{parts[-1]}"
        label_name = config.datasets.ravdess_label_map.get(emotion_code)
        if label_name is None:
            continue
        records.append(
            {
                "audio_path": str(wav_path),
                "label_name": label_name,
                "label_idx": label_to_index[label_name],
                "speaker_id": speaker_id,
                "source": "RAVDESS",
            }
        )
    if not records:
        raise FileNotFoundError(f"No valid RAVDESS WAV files found under {config.paths.ravdess_dir}.")
    return pd.DataFrame(records)


def _infer_tess_label(path: Path, config: AppConfig = CONFIG) -> Optional[str]:
    """Infer the TESS label from folder or filename metadata."""
    parent_name = path.parent.name.lower()
    for token in parent_name.replace("-", "_").split("_"):
        if token in config.datasets.tess_label_map:
            return config.datasets.tess_label_map[token]
    for token in path.stem.lower().replace("-", "_").split("_"):
        if token in config.datasets.tess_label_map:
            return config.datasets.tess_label_map[token]
    return None


def _infer_tess_speaker(path: Path) -> str:
    """Infer the TESS speaker identifier."""
    stem_tokens = path.stem.split("_")
    if not stem_tokens:
        return f"tess_{path.parent.name.lower()}"
    speaker_token = stem_tokens[0].lower()
    if speaker_token == "oa":
        speaker_token = "oaf"
    return f"tess_{speaker_token}"


def collect_tess_records(config: AppConfig = CONFIG) -> pd.DataFrame:
    """Collect TESS WAV files and map them to unified labels."""
    label_to_index = build_label_to_index(config)
    tess_root = config.paths.tess_dir / "TESS Toronto emotional speech set data"
    root = tess_root if tess_root.exists() else config.paths.tess_dir
    wav_files = list(root.glob("*/*.wav"))
    records: List[dict] = []
    for wav_path in tqdm(wav_files, desc="TESS collect"):
        label_name = _infer_tess_label(wav_path, config)
        if label_name is None:
            continue
        speaker_id = _infer_tess_speaker(wav_path)
        records.append(
            {
                "audio_path": str(wav_path),
                "label_name": label_name,
                "label_idx": label_to_index[label_name],
                "speaker_id": speaker_id,
                "source": "TESS",
            }
        )
    if not records:
        raise FileNotFoundError(f"No valid TESS WAV files found under {config.paths.tess_dir}.")
    return pd.DataFrame(records)


def _compute_split_counts(total_groups: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Dict[str, int]:
    """Compute discrete split sizes while guaranteeing at least one eval group."""
    if total_groups < 3:
        raise ValueError("Speaker-independent train/val/test split requires at least three speaker groups.")

    desired = {
        "train": total_groups * train_ratio,
        "val": total_groups * val_ratio,
        "test": total_groups * test_ratio,
    }
    split_counts = {name: int(math.floor(value)) for name, value in desired.items()}
    remainder = total_groups - sum(split_counts.values())
    for split_name, _ in sorted(desired.items(), key=lambda item: item[1] - math.floor(item[1]), reverse=True):
        if remainder <= 0:
            break
        split_counts[split_name] += 1
        remainder -= 1

    for split_name in ("val", "test"):
        if split_counts[split_name] == 0:
            donor = "train" if split_counts["train"] > 1 else max(split_counts, key=split_counts.get)
            split_counts[donor] -= 1
            split_counts[split_name] += 1

    while split_counts["train"] <= max(split_counts["val"], split_counts["test"]):
        donor = "val" if split_counts["val"] > split_counts["test"] else "test"
        if split_counts[donor] <= 1:
            break
        split_counts[donor] -= 1
        split_counts["train"] += 1

    return split_counts


def _split_source_by_speaker(dataframe: pd.DataFrame, config: AppConfig = CONFIG) -> pd.DataFrame:
    """Split one source by speaker while keeping entire speakers in one partition."""
    speaker_ids = sorted(dataframe["speaker_id"].unique().tolist())
    rng = random.Random(config.voice.random_seed)
    rng.shuffle(speaker_ids)
    split_counts = _compute_split_counts(
        total_groups=len(speaker_ids),
        train_ratio=config.voice.train_ratio,
        val_ratio=config.voice.val_ratio,
        test_ratio=config.voice.test_ratio,
    )
    train_end = split_counts["train"]
    val_end = train_end + split_counts["val"]
    assignments = {
        speaker_id: "train"
        for speaker_id in speaker_ids[:train_end]
    }
    assignments.update({speaker_id: "val" for speaker_id in speaker_ids[train_end:val_end]})
    assignments.update({speaker_id: "test" for speaker_id in speaker_ids[val_end:]})
    return dataframe.assign(split=dataframe["speaker_id"].map(assignments))


def speaker_independent_split(dataframe: pd.DataFrame, config: AppConfig = CONFIG) -> pd.DataFrame:
    """Perform a robust speaker-independent split across sources.

    RAVDESS has enough speakers for a standard train/val/test partition, but TESS
    only contains two speakers. To avoid speaker leakage and pathological source
    skew, TESS is assigned to the training pool when speaker-independent eval is
    requested.
    """
    set_random_seed(config.voice.random_seed)
    split_frames: List[pd.DataFrame] = []
    for source_name, source_df in dataframe.groupby("source", sort=False):
        speaker_count = int(source_df["speaker_id"].nunique())
        if speaker_count < 3 and config.voice.tess_train_only:
            LOGGER.warning(
                "%s only has %d unique speakers; assigning this source to the training split to preserve speaker independence.",
                source_name,
                speaker_count,
            )
            split_frames.append(source_df.assign(split="train"))
            continue
        split_frames.append(_split_source_by_speaker(source_df, config=config))
    merged = pd.concat(split_frames, ignore_index=True)
    return merged.sample(frac=1.0, random_state=config.voice.random_seed).reset_index(drop=True)


def build_voice_manifest(config: AppConfig = CONFIG, overwrite: bool = False) -> pd.DataFrame:
    """Build the merged voice manifest from RAVDESS and TESS."""
    config.ensure_directories()
    if config.paths.voice_manifest_path.exists() and not overwrite:
        manifest = pd.read_csv(config.paths.voice_manifest_path)
        LOGGER.info("Loaded existing voice manifest from %s", config.paths.voice_manifest_path)
        return manifest

    ravdess_df = collect_ravdess_records(config=config)
    tess_df = collect_tess_records(config=config)
    merged = pd.concat([ravdess_df, tess_df], ignore_index=True)
    manifest = speaker_independent_split(merged, config=config)
    manifest.to_csv(config.paths.voice_manifest_path, index=False)
    LOGGER.info("Saved voice manifest with %d records to %s", len(manifest), config.paths.voice_manifest_path)
    return manifest


def summarize_voice_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Log per-source, split, and emotion statistics for the voice dataset."""
    summary = (
        manifest.groupby(["source", "split", "label_name"])
        .size()
        .reset_index(name="count")
        .sort_values(["source", "split", "label_name"])
    )
    LOGGER.info("Voice dataset summary:\n%s", summary.to_string(index=False))
    return summary


def feature_cache_path(audio_path: Path, source: str, speaker_id: str, config: AppConfig = CONFIG) -> Path:
    """Build the output .npy feature cache path for one sample."""
    safe_speaker = speaker_id.replace(" ", "_").replace("/", "_")
    target_dir = config.paths.voice_feature_dir / source.lower() / safe_speaker
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / f"{audio_path.stem}.npy"


def cache_voice_features(config: AppConfig = CONFIG, overwrite: bool = False) -> pd.DataFrame:
    """Extract and cache voice features for the entire manifest."""
    manifest = build_voice_manifest(config=config, overwrite=overwrite)
    feature_paths: List[str] = []

    LOGGER.info("Caching voice features to %s", config.paths.voice_feature_dir)
    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Voice features"):
        audio_path = Path(row["audio_path"])
        cache_path = feature_cache_path(audio_path, row["source"], row["speaker_id"], config=config)
        if overwrite or not cache_path.exists():
            waveform = load_audio_fixed(audio_path, config=config)
            features = extract_feature_tensor(waveform, config=config)
            np.save(cache_path, features)
        feature_paths.append(str(cache_path))

    manifest = manifest.copy()
    manifest["feature_path"] = feature_paths
    manifest.to_csv(config.paths.voice_manifest_path, index=False)
    LOGGER.info("Updated voice manifest with cached features.")
    summarize_voice_manifest(manifest)
    return manifest


class VoiceEmotionDataset(Dataset):
    """Torch dataset for cached or on-the-fly voice emotion features."""

    def __init__(self, manifest: pd.DataFrame, split: str, augment: bool, config: AppConfig = CONFIG) -> None:
        """Initialize the dataset for one split."""
        self.config = config
        self.manifest = manifest.loc[manifest["split"] == split].reset_index(drop=True).copy()
        self.augment = augment
        self.augmenter = get_waveform_augmenter() if augment else None
        self.feature_extractor = get_voice_feature_extractor(config=config)

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.manifest)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int, str]:
        """Return waveform-derived model inputs, label index, and source path."""
        row = self.manifest.iloc[index]
        audio_path = Path(row["audio_path"])
        waveform = load_audio_fixed(audio_path, config=self.config)
        if self.augment and self.augmenter is not None:
            waveform = self.augmenter(samples=waveform, sample_rate=self.config.voice.sample_rate)
            waveform = pad_or_trim_audio(waveform.astype(np.float32), get_voice_window_samples(config=self.config))
        input_values, attention_mask = prepare_voice_model_inputs(
            waveform.astype(np.float32),
            feature_extractor=self.feature_extractor,
            config=self.config,
        )
        return input_values, attention_mask, int(row["label_idx"]), str(audio_path)


def prepare_voice_data(config: AppConfig = CONFIG, overwrite: bool = False) -> pd.DataFrame:
    """Prepare the voice dataset and cache extracted features."""
    return cache_voice_features(config=config, overwrite=overwrite)
