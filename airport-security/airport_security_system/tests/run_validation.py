"""Validation suite for trained models, fusion logic, and UI launch."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score

from src.data_preprocessing.face_dataset import build_face_manifest
from src.data_preprocessing.face_dataset import get_face_processor, prepare_face_pixel_values
from src.data_preprocessing.voice_dataset import (
    build_voice_manifest,
    get_voice_feature_extractor,
    load_audio_fixed,
    prepare_voice_data,
    prepare_voice_model_inputs,
)
from src.fusion.emotion_fusion import EmotionFusionEngine, ModalityReading, ThreatLevel
from src.inference.face_inference import load_face_model
from src.inference.voice_inference import load_voice_model
from src.ui.dashboard import launch_dashboard
from utils.config import CONFIG, AppConfig
from utils.logger import get_logger


LOGGER = get_logger(__name__)


def _face_transform_inference(image: np.ndarray, processor) -> torch.Tensor:
    """Prepare a face image for model inference."""
    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return prepare_face_pixel_values(rgb, processor=processor).unsqueeze(0)


def run_face_smoke_test(config: AppConfig = CONFIG) -> Dict[str, object]:
    """Load 20 random FER2013 test images and measure prediction accuracy."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_face_model(config.paths.face_model_path, config=config, device=device)
    processor = get_face_processor(config=config)
    manifest = build_face_manifest(config=config, overwrite=False)
    subset = manifest[(manifest["split"] == "test") & (manifest["source"] == "FER2013")]
    fer_test = subset.sample(n=min(20, len(subset)), random_state=config.face.random_seed)
    predictions: List[int] = []
    targets: List[int] = []
    label_names = list(config.datasets.emotions)
    for _, row in fer_test.iterrows():
        image = cv2.imread(str(row["image_path"]), cv2.IMREAD_GRAYSCALE)
        tensor = _face_transform_inference(image, processor=processor).to(device)
        with torch.no_grad():
            probabilities = torch.softmax(model(tensor), dim=1).squeeze(0)
        prediction = int(torch.argmax(probabilities).item())
        target = int(row["label_idx"])
        predictions.append(prediction)
        targets.append(target)
        LOGGER.info("Face smoke | actual=%s | predicted=%s", label_names[target], label_names[prediction])
    accuracy = float(accuracy_score(targets, predictions)) if targets else 0.0
    return {"name": "Face smoke test", "passed": True, "accuracy": accuracy}


def run_voice_smoke_test(config: AppConfig = CONFIG) -> Dict[str, object]:
    """Load 10 random RAVDESS test files and measure prediction accuracy."""
    prepare_voice_data(config=config, overwrite=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_voice_model(config.paths.voice_model_path, config=config, device=device)
    feature_extractor = get_voice_feature_extractor(config=config)
    manifest = build_voice_manifest(config=config, overwrite=False)
    subset = manifest[(manifest["split"] == "test") & (manifest["source"] == "RAVDESS")]
    ravdess_test = subset.sample(n=min(10, len(subset)), random_state=config.voice.random_seed)
    predictions: List[int] = []
    targets: List[int] = []
    label_names = list(config.datasets.emotions)
    for _, row in ravdess_test.iterrows():
        waveform = load_audio_fixed(Path(row["audio_path"]), config=config)
        input_values, attention_mask = prepare_voice_model_inputs(waveform, feature_extractor=feature_extractor, config=config)
        input_values = input_values.unsqueeze(0).to(device)
        attention_mask = attention_mask.unsqueeze(0).to(device)
        with torch.no_grad():
            probabilities = torch.softmax(model(input_values=input_values, attention_mask=attention_mask), dim=1).squeeze(0)
        prediction = int(torch.argmax(probabilities).item())
        target = int(row["label_idx"])
        predictions.append(prediction)
        targets.append(target)
        LOGGER.info("Voice smoke | actual=%s | predicted=%s", label_names[target], label_names[prediction])
    accuracy = float(accuracy_score(targets, predictions)) if targets else 0.0
    return {"name": "Voice smoke test", "passed": True, "accuracy": accuracy}


def run_fusion_test(config: AppConfig = CONFIG) -> Dict[str, object]:
    """Validate the weighted fusion and threat-score calculation."""
    engine = EmotionFusionEngine(config=config)
    face_probs = np.array([0.70, 0.10, 0.10, 0.02, 0.03, 0.03, 0.02], dtype=np.float32)
    voice_probs = np.array([0.10, 0.05, 0.65, 0.03, 0.05, 0.07, 0.05], dtype=np.float32)
    result = engine.fuse(ModalityReading("Angry", 0.70, face_probs), ModalityReading("Fear", 0.65, voice_probs))
    expected = config.fusion.face_weight * face_probs + config.fusion.voice_weight * voice_probs
    expected = expected / expected.sum()
    passed = np.allclose(result.fused_probabilities, expected, atol=1e-5) and result.threat_level in {ThreatLevel.HIGH, ThreatLevel.CRITICAL}
    return {"name": "Fusion test", "passed": bool(passed), "threat_score": result.threat_score}


def run_performance_test(config: AppConfig = CONFIG) -> Dict[str, object]:
    """Measure average model inference latency for face and voice pipelines."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    face_model = load_face_model(config.paths.face_model_path, config=config, device=device)
    voice_model = load_voice_model(config.paths.voice_model_path, config=config, device=device)
    face_processor = get_face_processor(config=config)
    voice_feature_extractor = get_voice_feature_extractor(config=config)
    face_manifest = build_face_manifest(config=config, overwrite=False)
    voice_manifest = build_voice_manifest(config=config, overwrite=False)
    face_samples = face_manifest[face_manifest["split"] == "test"].sample(n=min(5, len(face_manifest[face_manifest["split"] == "test"])), random_state=1)
    voice_samples = voice_manifest[voice_manifest["split"] == "test"].sample(n=min(5, len(voice_manifest[voice_manifest["split"] == "test"])), random_state=1)
    face_latencies: List[float] = []
    for _, row in face_samples.iterrows():
        image = cv2.imread(str(row["image_path"]), cv2.IMREAD_GRAYSCALE)
        tensor = _face_transform_inference(image, processor=face_processor).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        with torch.no_grad():
            _ = face_model(tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()
        face_latencies.append((time.perf_counter() - start_time) * 1000.0)
    voice_latencies: List[float] = []
    for _, row in voice_samples.iterrows():
        waveform = load_audio_fixed(Path(row["audio_path"]), config=config)
        input_values, attention_mask = prepare_voice_model_inputs(waveform, feature_extractor=voice_feature_extractor, config=config)
        input_values = input_values.unsqueeze(0).to(device)
        attention_mask = attention_mask.unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        with torch.no_grad():
            _ = voice_model(input_values=input_values, attention_mask=attention_mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        voice_latencies.append((time.perf_counter() - start_time) * 1000.0)
    face_latency = float(np.mean(face_latencies)) if face_latencies else float("inf")
    voice_latency = float(np.mean(voice_latencies)) if voice_latencies else float("inf")
    return {"name": "Performance test", "passed": face_latency < 50.0 and voice_latency < 100.0, "face_latency_ms": face_latency, "voice_latency_ms": voice_latency}


def run_ui_launch_test(config: AppConfig = CONFIG) -> Dict[str, object]:
    """Launch the dashboard in headless mode for five seconds."""
    try:
        exit_code = launch_dashboard(config=config, headless=True, auto_start=False, auto_close_ms=5000)
        passed = exit_code == 0
    except Exception:
        LOGGER.exception("UI launch test failed.")
        passed = False
    return {"name": "UI launch test", "passed": passed}


def run_all_tests(config: AppConfig = CONFIG) -> bool:
    """Run all validation tests and log a PASS/FAIL summary table."""
    results = [
        run_face_smoke_test(config=config),
        run_voice_smoke_test(config=config),
        run_fusion_test(config=config),
        run_performance_test(config=config),
        run_ui_launch_test(config=config),
    ]
    summary = pd.DataFrame(results)
    LOGGER.info("Validation summary:\n%s", summary.to_string(index=False))
    return bool(summary["passed"].all())


if __name__ == "__main__":
    run_all_tests()
