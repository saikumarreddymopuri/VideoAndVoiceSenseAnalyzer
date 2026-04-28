"""Emotion fusion and threat assessment logic."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from utils.config import CONFIG, AppConfig
from utils.logger import get_logger


LOGGER = get_logger(__name__)


class ThreatLevel(str, Enum):
    """Threat levels produced by the fusion engine."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class ModalityReading:
    """A modality prediction with probabilities and metadata."""

    emotion: Optional[str]
    confidence: float
    probabilities: Optional[np.ndarray]


@dataclass
class FusionResult:
    """Output of the multimodal fusion process."""

    fused_emotion: str
    fused_confidence: float
    fused_probabilities: np.ndarray
    threat_score: float
    threat_level: ThreatLevel


class EmotionFusionEngine:
    """Fuse face and voice predictions and log high-risk events."""

    def __init__(self, config: AppConfig = CONFIG) -> None:
        """Initialize the fusion engine and create alert logging files."""
        self.config = config
        self.threshold_scale = 1.0
        self.label_names = list(config.datasets.emotions)
        self.label_to_index = {label: index for index, label in enumerate(self.label_names)}
        self._ensure_alert_log()

    def _ensure_alert_log(self) -> None:
        """Ensure the alert CSV exists with a header row."""
        self.config.ensure_directories()
        if not self.config.paths.alerts_csv.exists():
            with self.config.paths.alerts_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(self.config.fusion.alert_log_columns)

    def set_threshold_scale(self, scale: float) -> None:
        """Adjust threat thresholds via the UI sensitivity control."""
        bounded_scale = max(self.config.fusion.sensitivity_min_scale, min(scale, self.config.fusion.sensitivity_max_scale))
        self.threshold_scale = bounded_scale

    def fuse(
        self,
        face_reading: Optional[ModalityReading],
        voice_reading: Optional[ModalityReading],
        frame: Optional[np.ndarray] = None,
    ) -> FusionResult:
        """Fuse face and voice probability vectors and compute a threat level."""
        face_probs = face_reading.probabilities if face_reading and face_reading.probabilities is not None else None
        voice_probs = voice_reading.probabilities if voice_reading and voice_reading.probabilities is not None else None

        if face_probs is not None and voice_probs is not None:
            combined = self.config.fusion.face_weight * face_probs + self.config.fusion.voice_weight * voice_probs
        elif face_probs is not None:
            combined = face_probs * self.config.fusion.single_modality_penalty
        elif voice_probs is not None:
            combined = voice_probs * self.config.fusion.single_modality_penalty
        else:
            combined = np.zeros(len(self.label_names), dtype=np.float32)
            combined[self.label_to_index["Neutral"]] = 1.0

        result = self.result_from_probabilities(combined)

        if result.threat_level in {ThreatLevel.HIGH, ThreatLevel.CRITICAL}:
            self._log_alert(
                face_reading=face_reading,
                voice_reading=voice_reading,
                fused_emotion=result.fused_emotion,
                threat_score=result.threat_score,
                threat_level=result.threat_level,
            )
        if result.threat_level == ThreatLevel.CRITICAL and frame is not None:
            self._save_screenshot(frame)
        return result

    def result_from_probabilities(self, probabilities: np.ndarray) -> FusionResult:
        """Build a FusionResult from an already-combined probability vector without side effects."""
        combined = probabilities.astype(np.float32)
        combined = combined / np.clip(combined.sum(), a_min=1e-6, a_max=None)
        fused_index = int(np.argmax(combined))
        fused_emotion = self.label_names[fused_index]
        fused_confidence = float(combined[fused_index])
        threat_score = self._compute_threat_score(combined)
        threat_level = self._map_threat_level(threat_score)
        return FusionResult(
            fused_emotion=fused_emotion,
            fused_confidence=fused_confidence,
            fused_probabilities=combined,
            threat_score=threat_score,
            threat_level=threat_level,
        )

    def _compute_threat_score(self, probabilities: np.ndarray) -> float:
        """Compute the weighted threat score from fused probabilities."""
        score = 0.0
        for label, probability in zip(self.label_names, probabilities):
            score += float(probability) * self.config.datasets.threat_weights[label]
        return score

    def _map_threat_level(self, threat_score: float) -> ThreatLevel:
        """Map the continuous threat score to a discrete level."""
        low_threshold = self.config.fusion.low_threshold * self.threshold_scale
        medium_threshold = self.config.fusion.medium_threshold * self.threshold_scale
        high_threshold = self.config.fusion.high_threshold * self.threshold_scale
        if threat_score < low_threshold:
            return ThreatLevel.LOW
        if threat_score < medium_threshold:
            return ThreatLevel.MEDIUM
        if threat_score < high_threshold:
            return ThreatLevel.HIGH
        return ThreatLevel.CRITICAL

    def threat_level_for_score(self, threat_score: float) -> ThreatLevel:
        """Public wrapper for converting a threat score into a threat level."""
        return self._map_threat_level(threat_score)

    def _log_alert(
        self,
        face_reading: Optional[ModalityReading],
        voice_reading: Optional[ModalityReading],
        fused_emotion: str,
        threat_score: float,
        threat_level: ThreatLevel,
    ) -> None:
        """Append a high-risk alert to alerts.csv."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row = [
            timestamp,
            face_reading.emotion if face_reading else "",
            round(face_reading.confidence, 4) if face_reading else "",
            voice_reading.emotion if voice_reading else "",
            round(voice_reading.confidence, 4) if voice_reading else "",
            fused_emotion,
            round(threat_score, 4),
            threat_level.value,
        ]
        with self.config.paths.alerts_csv.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(row)
        LOGGER.warning("Logged alert: %s | %s | %.3f", timestamp, threat_level.value, threat_score)

    def _save_screenshot(self, frame: np.ndarray) -> Optional[Path]:
        """Save a critical-event screenshot for incident review."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        screenshot_path = self.config.paths.screenshots_dir / f"critical_{timestamp}.png"
        if cv2.imwrite(str(screenshot_path), frame):
            LOGGER.warning("Saved CRITICAL event screenshot to %s", screenshot_path)
            return screenshot_path
        LOGGER.error("Failed to save CRITICAL event screenshot to %s", screenshot_path)
        return None
