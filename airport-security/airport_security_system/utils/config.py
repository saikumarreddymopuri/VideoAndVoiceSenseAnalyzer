"""Central configuration dataclasses for the airport security system."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Tuple


@dataclass(frozen=True)
class PathConfig:
    """File-system paths used across the project."""

    root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    data_dir: Path = field(init=False)
    fer_dir: Path = field(init=False)
    ckplus_dir: Path = field(init=False)
    ravdess_dir: Path = field(init=False)
    tess_dir: Path = field(init=False)
    voice_feature_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    face_model_path: Path = field(init=False)
    face_latest_checkpoint_path: Path = field(init=False)
    face_bundle_dir: Path = field(init=False)
    voice_model_path: Path = field(init=False)
    voice_latest_checkpoint_path: Path = field(init=False)
    voice_bundle_dir: Path = field(init=False)
    src_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)
    plots_dir: Path = field(init=False)
    alerts_csv: Path = field(init=False)
    screenshots_dir: Path = field(init=False)
    face_manifest_path: Path = field(init=False)
    voice_manifest_path: Path = field(init=False)
    face_history_path: Path = field(init=False)
    voice_history_path: Path = field(init=False)
    sessions_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", self.root / "data")
        object.__setattr__(self, "fer_dir", self.data_dir / "fer2013")
        object.__setattr__(self, "ckplus_dir", self.data_dir / "ckplus")
        object.__setattr__(self, "ravdess_dir", self.data_dir / "ravdess")
        object.__setattr__(self, "tess_dir", self.data_dir / "tess")
        object.__setattr__(self, "voice_feature_dir", self.data_dir / "voice_features")
        object.__setattr__(self, "models_dir", self.root / "models")
        object.__setattr__(self, "face_model_path", self.models_dir / "face" / "resnet18_face_emotion.pth")
        object.__setattr__(self, "face_latest_checkpoint_path", self.models_dir / "face" / "resnet18_face_emotion_latest.pth")
        object.__setattr__(self, "face_bundle_dir", self.models_dir / "face" / "pretrained_bundle_v2")
        object.__setattr__(self, "voice_model_path", self.models_dir / "voice" / "voice_emotion_model.pth")
        object.__setattr__(self, "voice_latest_checkpoint_path", self.models_dir / "voice" / "voice_emotion_model_latest.pth")
        object.__setattr__(self, "voice_bundle_dir", self.models_dir / "voice" / "pretrained_bundle_v2")
        object.__setattr__(self, "src_dir", self.root / "src")
        object.__setattr__(self, "logs_dir", self.root / "logs")
        object.__setattr__(self, "plots_dir", self.root / "plots")
        object.__setattr__(self, "alerts_csv", self.logs_dir / "alerts.csv")
        object.__setattr__(self, "screenshots_dir", self.logs_dir / "screenshots")
        object.__setattr__(self, "face_manifest_path", self.data_dir / "face_manifest.csv")
        object.__setattr__(self, "voice_manifest_path", self.data_dir / "voice_manifest.csv")
        object.__setattr__(self, "face_history_path", self.plots_dir / "face_training_history.csv")
        object.__setattr__(self, "voice_history_path", self.plots_dir / "voice_training_history.csv")
        object.__setattr__(self, "sessions_dir", self.logs_dir / "sessions")

    def ensure_directories(self) -> None:
        """Create all core directories if they do not already exist."""
        required_paths = [
            self.root,
            self.data_dir,
            self.fer_dir,
            self.ckplus_dir,
            self.ravdess_dir,
            self.tess_dir,
            self.voice_feature_dir,
            self.models_dir / "face",
            self.models_dir / "voice",
            self.face_bundle_dir,
            self.voice_bundle_dir,
            self.src_dir,
            self.logs_dir,
            self.plots_dir,
            self.screenshots_dir,
            self.sessions_dir,
        ]
        for path in required_paths:
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class FaceTrainingConfig:
    """Face model hyperparameters and preprocessing settings."""

    image_size: int = 224
    batch_size: int = 32
    learning_rate: float = 2e-5
    classifier_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    min_epochs: int = 60
    max_epochs: int = 60
    t_max: int = 50
    dropout: float = 0.4
    label_smoothing: float = 0.1
    patience: int = 10
    gradient_clip_norm: float = 1.0
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    num_classes: int = 7
    target_val_accuracy: float = 0.65
    rolling_window: int = 5
    num_workers: int = 0
    random_seed: int = 42
    pretrained_model_id: str = "trpakov/vit-face-expression"
    freeze_backbone_epochs: int = 3


@dataclass(frozen=True)
class VoiceTrainingConfig:
    """Voice model hyperparameters and preprocessing settings."""

    sample_rate: int = 16000
    audio_duration_seconds: int = 3
    audio_stride_seconds: int = 1
    batch_size: int = 8
    learning_rate: float = 1e-5
    classifier_learning_rate: float = 5e-5
    finetune_learning_rate: float = 5e-6
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    min_epochs: int = 15
    max_epochs: int = 25
    patience: int = 15
    finetune_epochs: int = 8
    finetune_patience: int = 6
    gradient_clip_norm: float = 1.0
    num_classes: int = 7
    fixed_frames: int = 130
    mfcc_count: int = 40
    mel_bins: int = 128
    chroma_bins: int = 12
    spectral_contrast_bins: int = 7
    lstm_hidden_size: int = 256
    gru_hidden_size: int = 128
    lstm_layers: int = 2
    gru_layers: int = 1
    dropout_after_lstm: float = 0.4
    dropout_after_gru: float = 0.3
    dropout_classifier: float = 0.3
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    target_val_accuracy: float = 0.70
    num_workers: int = 0
    chunk_size: int = 1024
    random_seed: int = 42
    tess_train_only: bool = True
    pretrained_model_id: str = "Dpngtm/wav2vec2-emotion-recognition"
    secondary_pretrained_model_id: str = "lunapetunia/wav2vec2-emotion-ravdess-tess-cremad"
    secondary_blend_weight: float = 0.65
    secondary_gate_emotion: str = "Angry"
    freeze_feature_encoder_epochs: int = 2

    @property
    def feature_dim(self) -> int:
        """Return the per-frame concatenated audio feature dimension."""
        return (
            self.mfcc_count * 3
            + self.mel_bins
            + self.chroma_bins
            + self.spectral_contrast_bins
            + 2
        )

    @property
    def window_samples(self) -> int:
        """Return the fixed audio window size in samples."""
        return self.sample_rate * self.audio_duration_seconds

    @property
    def stride_samples(self) -> int:
        """Return the sliding inference stride in samples."""
        return self.sample_rate * self.audio_stride_seconds


@dataclass(frozen=True)
class FusionConfig:
    """Fusion and threat-assessment settings."""

    face_weight: float = 0.55
    voice_weight: float = 0.45
    single_modality_penalty: float = 0.75
    low_threshold: float = 0.30
    medium_threshold: float = 0.55
    high_threshold: float = 0.75
    sensitivity_min_scale: float = 0.8
    sensitivity_max_scale: float = 1.2
    alert_log_columns: Tuple[str, ...] = (
        "timestamp",
        "face_emotion",
        "face_conf",
        "voice_emotion",
        "voice_conf",
        "fused_emotion",
        "threat_score",
        "threat_level",
    )


@dataclass(frozen=True)
class UIConfig:
    """Dashboard and display settings."""

    min_width: int = 1280
    min_height: int = 800
    video_fps: int = 25
    overlay_hz: int = 10
    state_poll_interval_ms: int = 100
    server_host: str = "127.0.0.1"
    server_port: int = 38417
    server_port_search_span: int = 20
    process_every_n_frames: int = 10
    auto_start_session_on_page_load: bool = True
    session_duration_seconds: int = 20
    session_min_confidence: float = 0.35
    session_recency_bias: float = 0.20
    session_top_risk_fraction: float = 0.25
    session_sustained_risk_weight: float = 0.70
    session_peak_risk_weight: float = 0.30
    unmirror_webcam_feed: bool = True
    stream_jpeg_quality: int = 85
    dark_background: str = "#0D1117"
    text_color: str = "#E6EDF3"
    subdued_text_color: str = "#8B949E"
    low_color: str = "#2EA043"
    medium_color: str = "#D29922"
    high_color: str = "#FB8500"
    critical_color: str = "#F85149"
    accent_color: str = "#58A6FF"
    neutral_color: str = "#6E7681"
    font_family: str = "Segoe UI"
    monospace_font_family: str = "Consolas"
    pulse_interval_ms: int = 500
    probability_animation_step: float = 0.2


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset identifiers and class mappings."""

    emotions: Tuple[str, ...] = (
        "Angry",
        "Disgust",
        "Fear",
        "Happy",
        "Sad",
        "Surprise",
        "Neutral",
    )
    kaggle_datasets: Dict[str, str] = field(
        default_factory=lambda: {
            "fer2013": "msambare/fer2013",
            "ckplus": "shawon10/ckplus",
            "ravdess": "uwrfkaggler/ravdess-emotional-speech-audio",
            "tess": "ejlok1/toronto-emotional-speech-set-tess",
        }
    )
    fer_label_map: Dict[int, str] = field(
        default_factory=lambda: {
            0: "Angry",
            1: "Disgust",
            2: "Fear",
            3: "Happy",
            4: "Sad",
            5: "Surprise",
            6: "Neutral",
        }
    )
    ckplus_label_map: Dict[str, str] = field(
        default_factory=lambda: {
            "anger": "Angry",
            "angry": "Angry",
            "contempt": "Neutral",
            "disgust": "Disgust",
            "fear": "Fear",
            "happy": "Happy",
            "sad": "Sad",
            "sadness": "Sad",
            "surprise": "Surprise",
            "neutral": "Neutral",
        }
    )
    ravdess_label_map: Dict[str, str] = field(
        default_factory=lambda: {
            "01": "Neutral",
            "02": "Neutral",
            "03": "Happy",
            "04": "Sad",
            "05": "Angry",
            "06": "Fear",
            "07": "Disgust",
            "08": "Surprise",
        }
    )
    tess_label_map: Dict[str, str] = field(
        default_factory=lambda: {
            "angry": "Angry",
            "disgust": "Disgust",
            "fear": "Fear",
            "happy": "Happy",
            "neutral": "Neutral",
            "sad": "Sad",
            "ps": "Surprise",
            "surprise": "Surprise",
            "surprised": "Surprise",
        }
    )
    threat_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "Angry": 1.0,
            "Disgust": 1.0,
            "Fear": 1.0,
            "Happy": 0.0,
            "Neutral": 0.0,
            "Sad": 0.5,
            "Surprise": 0.5,
        }
    )


@dataclass(frozen=True)
class AppConfig:
    """Top-level project configuration."""

    paths: PathConfig = field(default_factory=PathConfig)
    face: FaceTrainingConfig = field(default_factory=FaceTrainingConfig)
    voice: VoiceTrainingConfig = field(default_factory=VoiceTrainingConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    datasets: DatasetConfig = field(default_factory=DatasetConfig)

    def ensure_directories(self) -> None:
        """Create all configured directories."""
        self.paths.ensure_directories()

    def with_server_port(self, port: int) -> "AppConfig":
        """Return a copy of the config with an overridden dashboard port."""
        return replace(self, ui=replace(self.ui, server_port=port))


CONFIG = AppConfig()
