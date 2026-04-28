"""Voice emotion model wrapper and real-time inference worker."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import pyaudio
import torch
import torch.nn as nn
from transformers import AutoModelForAudioClassification

from src.data_preprocessing.voice_dataset import (
    canonicalize_voice_label,
    get_voice_feature_extractor,
    prepare_voice_model_inputs,
)
from utils.config import CONFIG, AppConfig
from utils.logger import get_logger


LOGGER = get_logger(__name__)


@dataclass
class VoiceInferenceResult:
    """Voice inference output payload."""

    emotion: str
    confidence: float
    probabilities: np.ndarray
    waveform: np.ndarray
    spectrogram: np.ndarray


def _resolve_voice_model_source(config: AppConfig = CONFIG, model_source: Optional[str | Path] = None) -> tuple[str | Path, bool]:
    """Return the preferred pretrained voice model source and locality flag."""
    if model_source is not None:
        resolved = model_source
    elif (config.paths.voice_bundle_dir / "config.json").exists():
        resolved = config.paths.voice_bundle_dir
    else:
        resolved = config.voice.pretrained_model_id
    return resolved, isinstance(resolved, Path)


def _resolve_secondary_voice_model_source(config: AppConfig = CONFIG) -> tuple[str | Path, bool]:
    """Return the preferred secondary voice-model source for gated ensembling."""
    secondary_dir = config.paths.voice_bundle_dir / "secondary"
    if (secondary_dir / "config.json").exists():
        return secondary_dir, True
    return config.voice.secondary_pretrained_model_id, False


def _build_voice_logit_reorder(id2label: dict[int, str], config: AppConfig = CONFIG) -> list[int]:
    """Build the source-to-canonical logit reorder mapping."""
    normalized = {int(index): canonicalize_voice_label(label) for index, label in id2label.items()}
    return [
        next(index for index, label_name in normalized.items() if label_name == target_name)
        for target_name in config.datasets.emotions
    ]


class VoiceEmotionModel(nn.Module):
    """Pretrained audio-classification model aligned to canonical emotion ordering."""

    def __init__(
        self,
        config: AppConfig = CONFIG,
        model_source: Optional[str | Path] = None,
        local_files_only: Optional[bool] = None,
        enable_secondary_ensemble: bool = True,
    ) -> None:
        """Initialize the pretrained voice emotion model."""
        super().__init__()
        resolved_source, inferred_local = _resolve_voice_model_source(config=config, model_source=model_source)
        use_local_files_only = inferred_local if local_files_only is None else local_files_only
        self.backbone = AutoModelForAudioClassification.from_pretrained(
            resolved_source,
            local_files_only=use_local_files_only,
        )
        reorder = torch.tensor(_build_voice_logit_reorder(self.backbone.config.id2label, config=config), dtype=torch.long)
        self.register_buffer("logit_reorder", reorder, persistent=False)
        self.secondary_backbone: Optional[nn.Module] = None
        self.secondary_blend_weight = config.voice.secondary_blend_weight
        self.secondary_gate_index = list(config.datasets.emotions).index(config.voice.secondary_gate_emotion)
        secondary_reorder = torch.empty(0, dtype=torch.long)
        if enable_secondary_ensemble and config.voice.secondary_pretrained_model_id:
            secondary_source, secondary_local = _resolve_secondary_voice_model_source(config=config)
            self.secondary_backbone = AutoModelForAudioClassification.from_pretrained(
                secondary_source,
                local_files_only=secondary_local,
            )
            secondary_reorder = torch.tensor(
                _build_voice_logit_reorder(self.secondary_backbone.config.id2label, config=config),
                dtype=torch.long,
            )
        self.register_buffer("secondary_logit_reorder", secondary_reorder, persistent=False)

    def forward(self, input_values: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass that returns logits in canonical label order."""
        primary_logits = self.backbone(input_values=input_values, attention_mask=attention_mask).logits
        primary_logits = primary_logits.index_select(dim=1, index=self.logit_reorder.to(primary_logits.device))
        if self.secondary_backbone is None:
            return primary_logits

        primary_probabilities = torch.softmax(primary_logits, dim=1)
        gate_mask = torch.argmax(primary_probabilities, dim=1) == self.secondary_gate_index
        if not bool(gate_mask.any()):
            return primary_logits

        secondary_logits = self.secondary_backbone(input_values=input_values, attention_mask=attention_mask).logits
        secondary_logits = secondary_logits.index_select(dim=1, index=self.secondary_logit_reorder.to(secondary_logits.device))
        secondary_probabilities = torch.softmax(secondary_logits, dim=1)
        blended_probabilities = primary_probabilities.clone()
        blended_probabilities[gate_mask] = (
            (1.0 - self.secondary_blend_weight) * primary_probabilities[gate_mask]
            + self.secondary_blend_weight * secondary_probabilities[gate_mask]
        )
        return torch.log(blended_probabilities.clamp_min(1e-8))

    def freeze_feature_encoder(self) -> None:
        """Freeze the pretrained acoustic backbone and leave the classifier trainable."""
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad = name.startswith("projector") or name.startswith("classifier")

    def unfreeze_feature_encoder(self) -> None:
        """Unfreeze the full pretrained voice model."""
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True

    def save_bundle(self, target_dir: Path) -> None:
        """Persist the full pretrained bundle for offline local loading."""
        target_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(target_dir, safe_serialization=False)
        if self.secondary_backbone is not None:
            secondary_dir = target_dir / "secondary"
            secondary_dir.mkdir(parents=True, exist_ok=True)
            self.secondary_backbone.save_pretrained(secondary_dir, safe_serialization=False)


def load_voice_model(model_path: Path, config: AppConfig = CONFIG, device: Optional[torch.device] = None) -> VoiceEmotionModel:
    """Load a trained voice emotion model checkpoint."""
    runtime_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=runtime_device, weights_only=False) if model_path.exists() else {}
    #model_source = checkpoint.get("model_source")
    model_source = None
    model = VoiceEmotionModel(config=config, model_source=model_source, enable_secondary_ensemble=True)
    state_dict = checkpoint.get("model_state_dict")
    if state_dict:
        try:
            model.load_state_dict(state_dict, strict=False)
        except RuntimeError:
            LOGGER.warning("Voice checkpoint state dict was incompatible with the active architecture. Falling back to the pretrained bundle.", exc_info=True)
    model.to(runtime_device)
    model.eval()
    return model


class VoiceInferenceWorker(threading.Thread):
    """Background PyAudio capture thread with sliding-window voice inference."""

    def __init__(
        self,
        output_queue: "queue.Queue[dict]",
        config: AppConfig = CONFIG,
        model_path: Optional[Path] = None,
        microphone_device_index: Optional[int] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        """Initialize the audio capture and model runtime."""
        super().__init__(daemon=True)
        self.config = config
        self.output_queue = output_queue
        self.model_path = model_path or config.paths.voice_model_path
        self.microphone_device_index = microphone_device_index
        self.stop_event = stop_event or threading.Event()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_voice_model(self.model_path, config=self.config, device=self.device)
        self.feature_extractor = get_voice_feature_extractor(config=self.config)
        self.label_names = list(config.datasets.emotions)
        self.pyaudio_instance: Optional[pyaudio.PyAudio] = None
        self.stream: Optional[pyaudio.Stream] = None
        self._latest_waveform = np.zeros(self.config.voice.window_samples, dtype=np.float32)
        self._latest_spectrogram = np.zeros((self.config.voice.mel_bins, self.config.voice.fixed_frames), dtype=np.float32)
        self._state_lock = threading.Lock()

    @property
    def latest_waveform(self) -> np.ndarray:
        """Return the latest waveform snapshot for UI plotting."""
        with self._state_lock:
            return self._latest_waveform.copy()

    @property
    def latest_spectrogram(self) -> np.ndarray:
        """Return the latest spectrogram snapshot for UI plotting."""
        with self._state_lock:
            return self._latest_spectrogram.copy()

    def stop(self) -> None:
        """Request thread shutdown."""
        self.stop_event.set()

    def _open_stream(self) -> None:
        """Open a PyAudio input stream."""
        self.pyaudio_instance = pyaudio.PyAudio()
        self.stream = self.pyaudio_instance.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.config.voice.sample_rate,
            input=True,
            frames_per_buffer=self.config.voice.chunk_size,
            input_device_index=self.microphone_device_index,
        )

    def _close_stream(self) -> None:
        """Close the PyAudio stream cleanly."""
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        if self.pyaudio_instance is not None:
            self.pyaudio_instance.terminate()
            self.pyaudio_instance = None

    def _predict(self, audio_window: np.ndarray) -> VoiceInferenceResult:
        """Run pretrained voice emotion inference on one audio window."""
        mel_for_ui = librosa.power_to_db(
            librosa.feature.melspectrogram(
                y=audio_window,
                sr=self.config.voice.sample_rate,
                n_fft=2048,
                hop_length=512,
                n_mels=self.config.voice.mel_bins,
            ),
            ref=np.max,
        )
        mel_for_ui = mel_for_ui[:, : self.config.voice.fixed_frames]
        if mel_for_ui.shape[1] < self.config.voice.fixed_frames:
            mel_for_ui = np.pad(mel_for_ui, ((0, 0), (0, self.config.voice.fixed_frames - mel_for_ui.shape[1])))
        input_values, attention_mask = prepare_voice_model_inputs(
            audio_window.astype(np.float32),
            feature_extractor=self.feature_extractor,
            config=self.config,
        )
        input_values = input_values.unsqueeze(0).to(self.device)
        attention_mask = attention_mask.unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(input_values=input_values, attention_mask=attention_mask)
            probabilities = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)
        label_index = int(np.argmax(probabilities))
        result = VoiceInferenceResult(
            emotion=self.label_names[label_index],
            confidence=float(probabilities[label_index]),
            probabilities=probabilities,
            waveform=audio_window.copy(),
            spectrogram=mel_for_ui.astype(np.float32),
        )
        with self._state_lock:
            self._latest_waveform = result.waveform.copy()
            self._latest_spectrogram = result.spectrogram.copy()
        return result

    def run(self) -> None:
        """Capture microphone audio and emit sliding-window predictions."""
        audio_buffer = np.zeros(0, dtype=np.float32)
        processed_samples = 0
        try:
            self._open_stream()
            LOGGER.info("Voice inference worker started.")
            while not self.stop_event.is_set():
                if self.stream is None:
                    break
                raw_chunk = self.stream.read(self.config.voice.chunk_size, exception_on_overflow=False)
                chunk = np.frombuffer(raw_chunk, dtype=np.int16).astype(np.float32) / 32768.0
                audio_buffer = np.concatenate([audio_buffer, chunk])
                if len(audio_buffer) > self.config.voice.window_samples * 3:
                    audio_buffer = audio_buffer[-self.config.voice.window_samples * 3 :]
                processed_samples += len(chunk)

                while processed_samples >= self.config.voice.stride_samples and len(audio_buffer) >= self.config.voice.window_samples:
                    processed_samples -= self.config.voice.stride_samples
                    window = audio_buffer[-self.config.voice.window_samples :]
                    result = self._predict(window)
                    self.output_queue.put(
                        {
                            "modality": "voice",
                            "emotion": result.emotion,
                            "confidence": result.confidence,
                            "probabilities": result.probabilities,
                            "waveform": result.waveform,
                            "spectrogram": result.spectrogram,
                            "timestamp": time.time(),
                        }
                    )
        except Exception:
            LOGGER.exception("Voice inference worker encountered an error.")
        finally:
            self._close_stream()
            LOGGER.info("Voice inference worker stopped.")
