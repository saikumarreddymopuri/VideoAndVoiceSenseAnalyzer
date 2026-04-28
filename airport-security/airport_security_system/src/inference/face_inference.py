"""Face emotion inference using YOLOv8, MediaPipe, and a pretrained ViT classifier."""

from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Deque, Optional

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForImageClassification
from ultralytics import YOLO

from src.data_preprocessing.face_dataset import canonicalize_face_label, get_face_processor, prepare_face_pixel_values
from utils.config import CONFIG, AppConfig
from utils.logger import get_logger


LOGGER = get_logger(__name__)


def _resolve_face_model_source(config: AppConfig = CONFIG, model_source: Optional[str | Path] = None) -> tuple[str | Path, bool]:
    """Return the preferred pretrained face model source and locality flag."""

    print("DEBUG MODEL PATH:", config.paths.face_bundle_dir)
    print("CONFIG EXISTS:", (config.paths.face_bundle_dir / "config.json").exists())

    if model_source is not None:
        resolved = model_source
    elif (config.paths.face_bundle_dir / "config.json").exists():
        resolved = config.paths.face_bundle_dir
    else:
        resolved = config.face.pretrained_model_id

    return resolved, isinstance(resolved, Path)


def _build_face_logit_reorder(id2label: dict[int, str], config: AppConfig = CONFIG) -> list[int]:
    """Build the source-to-canonical logit reorder mapping."""
    normalized = {int(index): canonicalize_face_label(label) for index, label in id2label.items()}
    return [
        next(index for index, label_name in normalized.items() if label_name == target_name)
        for target_name in config.datasets.emotions
    ]


class FaceEmotionModel(nn.Module):
    """Pretrained image-classification model aligned to canonical emotion ordering."""

    def __init__(
        self,
        config: AppConfig = CONFIG,
        model_source: Optional[str | Path] = None,
        local_files_only: Optional[bool] = None,
    ) -> None:
        """Initialize the pretrained face emotion model."""
        super().__init__()
        resolved_source, inferred_local = _resolve_face_model_source(config=config, model_source=model_source)
        use_local_files_only = inferred_local if local_files_only is None else local_files_only
        self.backbone = AutoModelForImageClassification.from_pretrained(
            resolved_source,
            local_files_only=use_local_files_only,
        )
        reorder = torch.tensor(_build_face_logit_reorder(self.backbone.config.id2label, config=config), dtype=torch.long)
        self.register_buffer("logit_reorder", reorder, persistent=False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return logits reordered to match the project's canonical labels."""
        logits = self.backbone(pixel_values=pixel_values).logits
        return logits.index_select(dim=1, index=self.logit_reorder.to(logits.device))

    def freeze_backbone(self) -> None:
        """Freeze all backbone layers except the classification head."""
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad = name.startswith("classifier")

    def unfreeze_backbone(self) -> None:
        """Unfreeze the full pretrained face model."""
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True

    def save_bundle(self, target_dir: Path) -> None:
        """Persist the full pretrained bundle for offline local loading."""
        target_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(target_dir, safe_serialization=False)


def build_face_model(
    config: AppConfig = CONFIG,
    model_source: Optional[str | Path] = None,
    local_files_only: Optional[bool] = None,
) -> FaceEmotionModel:
    """Construct the pretrained face emotion model."""
    return FaceEmotionModel(config=config, model_source=model_source, local_files_only=local_files_only)


def load_face_model(model_path: Path, config: AppConfig = CONFIG, device: Optional[torch.device] = None) -> nn.Module:
    """Load a trained face emotion model checkpoint."""
    runtime_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=runtime_device, weights_only=False) if model_path.exists() else {}
    #model_source = checkpoint.get("model_source")
    model_source = None
    model = build_face_model(config=config, model_source=model_source)
    state_dict = checkpoint.get("model_state_dict")
    if state_dict:
        try:
            model.load_state_dict(state_dict, strict=False)
        except RuntimeError:
            LOGGER.warning("Face checkpoint state dict was incompatible with the active architecture. Falling back to the pretrained bundle.", exc_info=True)
    model.to(runtime_device)
    model.eval()
    return model


@dataclass
class FaceOverlayState:
    """Latest face inference state used for rendering and UI updates."""

    emotion: Optional[str]
    confidence: float
    probabilities: Optional[np.ndarray]
    bounding_box: Optional[tuple[int, int, int, int]]
    person_detected: bool
    timestamp: float


class FaceInferenceWorker(threading.Thread):
    """Background webcam thread for face emotion inference."""

    def __init__(
        self,
        output_queue: "queue.Queue[dict]",
        config: AppConfig = CONFIG,
        model_path: Optional[Path] = None,
        camera_index: int = 0,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        """Initialize the worker and load all face-detection components."""
        super().__init__(daemon=True)
        self.config = config
        self.output_queue = output_queue
        self.model_path = model_path or config.paths.face_model_path
        self.camera_index = camera_index
        self.stop_event = stop_event or threading.Event()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_face_model(self.model_path, config=self.config, device=self.device)
        self.yolo_model = YOLO("yolov8n.pt")
        self.face_detector = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
        self.processor = get_face_processor(config=self.config)
        self.label_names = list(config.datasets.emotions)
        self.prediction_buffer: Deque[str] = deque(maxlen=config.face.rolling_window)
        self.probability_buffer: Deque[np.ndarray] = deque(maxlen=config.face.rolling_window)
        self._latest_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self._overlay_state = FaceOverlayState(
            emotion=None,
            confidence=0.0,
            probabilities=None,
            bounding_box=None,
            person_detected=False,
            timestamp=time.time(),
        )
        self._state_lock = threading.Lock()
        self._inference_in_flight = False
        self._frame_counter = 0
        self.capture: Optional[cv2.VideoCapture] = None

    @property
    def latest_frame(self) -> np.ndarray:
        """Return the latest annotated frame."""
        with self._state_lock:
            return self._latest_frame.copy()

    @property
    def latest_state(self) -> FaceOverlayState:
        """Return a copy of the latest inference state."""
        with self._state_lock:
            probabilities = None if self._overlay_state.probabilities is None else self._overlay_state.probabilities.copy()
            return FaceOverlayState(
                emotion=self._overlay_state.emotion,
                confidence=self._overlay_state.confidence,
                probabilities=probabilities,
                bounding_box=self._overlay_state.bounding_box,
                person_detected=self._overlay_state.person_detected,
                timestamp=self._overlay_state.timestamp,
            )

    def stop(self) -> None:
        """Request worker shutdown."""
        self.stop_event.set()

    def _update_latest_frame(self, frame: np.ndarray) -> None:
        """Store the latest annotated frame for UI rendering."""
        with self._state_lock:
            self._latest_frame = frame.copy()

    def _set_overlay_state(
        self,
        emotion: Optional[str],
        confidence: float,
        probabilities: Optional[np.ndarray],
        bounding_box: Optional[tuple[int, int, int, int]],
        person_detected: bool,
    ) -> FaceOverlayState:
        """Store the latest inference state."""
        new_state = FaceOverlayState(
            emotion=emotion,
            confidence=confidence,
            probabilities=None if probabilities is None else probabilities.copy(),
            bounding_box=bounding_box,
            person_detected=person_detected,
            timestamp=time.time(),
        )
        with self._state_lock:
            self._overlay_state = new_state
        return FaceOverlayState(
            emotion=new_state.emotion,
            confidence=new_state.confidence,
            probabilities=None if new_state.probabilities is None else new_state.probabilities.copy(),
            bounding_box=new_state.bounding_box,
            person_detected=new_state.person_detected,
            timestamp=new_state.timestamp,
        )

    def _detect_person_boxes(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Run YOLOv8 person detection and return bounding boxes."""
        results = self.yolo_model.predict(frame, classes=[0], verbose=False, device=0 if self.device.type == "cuda" else "cpu")
        boxes: list[tuple[int, int, int, int]] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes.xyxy.detach().cpu().numpy():
                x1, y1, x2, y2 = [int(value) for value in box[:4]]
                boxes.append((x1, y1, x2, y2))
        return boxes

    def _extract_face_roi(self, person_crop: np.ndarray) -> Optional[tuple[np.ndarray, tuple[int, int, int, int]]]:
        """Use MediaPipe to detect a face inside a person crop."""
        if person_crop.size == 0:
            return None
        rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
        detections = self.face_detector.process(rgb_crop)
        if not detections.detections:
            return None

        bbox = detections.detections[0].location_data.relative_bounding_box
        crop_height, crop_width = person_crop.shape[:2]
        x1 = max(int(bbox.xmin * crop_width), 0)
        y1 = max(int(bbox.ymin * crop_height), 0)
        width = int(bbox.width * crop_width)
        height = int(bbox.height * crop_height)
        x2 = min(x1 + width, crop_width)
        y2 = min(y1 + height, crop_height)
        face_roi = person_crop[y1:y2, x1:x2]
        if face_roi.size == 0:
            return None
        return face_roi, (x1, y1, x2, y2)

    def _smooth_prediction(self, probabilities: np.ndarray) -> tuple[str, float, np.ndarray]:
        """Apply a rolling majority vote with averaged probabilities."""
        label_name = self.label_names[int(np.argmax(probabilities))]
        self.prediction_buffer.append(label_name)
        self.probability_buffer.append(probabilities)
        majority_label = Counter(self.prediction_buffer).most_common(1)[0][0]
        averaged_probs = np.mean(np.stack(self.probability_buffer, axis=0), axis=0)
        confidence = float(averaged_probs[self.label_names.index(majority_label)])
        return majority_label, confidence, averaged_probs.astype(np.float32)

    def _predict_face(self, face_roi: np.ndarray) -> tuple[str, float, np.ndarray]:
        """Run the pretrained face emotion model on one face ROI."""
        rgb_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        tensor = prepare_face_pixel_values(rgb_face, processor=self.processor).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)
        return self._smooth_prediction(probabilities)

    def _annotate_frame(self, frame: np.ndarray, state: FaceOverlayState) -> np.ndarray:
        """Draw the latest available overlays on a live frame."""
        annotated = frame.copy()
        status_color = (46, 160, 67) if state.person_detected else (248, 81, 73)
        status_text = "Person Detected" if state.person_detected else "No Person"
        cv2.putText(annotated, status_text, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2, cv2.LINE_AA)

        if state.person_detected and state.bounding_box is not None:
            x1, y1, x2, y2 = state.bounding_box
            color = (88, 166, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            if state.emotion is not None:
                label = f"{state.emotion}: {state.confidence:.2f}"
                cv2.putText(annotated, label, (x1, max(y1 - 12, 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
                bar_width = max(1, x2 - x1)
                filled_width = int(bar_width * max(0.0, min(1.0, state.confidence)))
                cv2.rectangle(annotated, (x1, y2 + 8), (x2, y2 + 18), (22, 27, 34), -1)
                cv2.rectangle(annotated, (x1, y2 + 8), (x1 + filled_width, y2 + 18), color, -1)

        if self._inference_in_flight:
            cv2.putText(annotated, "Analyzing...", (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (210, 153, 34), 2, cv2.LINE_AA)
        return annotated

    def _process_frame(self, frame: np.ndarray) -> None:
        """Run face inference on a sampled frame without blocking capture."""
        try:
            person_boxes = self._detect_person_boxes(frame)
            if not person_boxes:
                state = self._set_overlay_state(
                    emotion=None,
                    confidence=0.0,
                    probabilities=None,
                    bounding_box=None,
                    person_detected=False,
                )
                self.output_queue.put(
                    {
                        "modality": "face",
                        "emotion": state.emotion,
                        "confidence": state.confidence,
                        "probabilities": state.probabilities,
                        "bounding_box": state.bounding_box,
                        "person_detected": state.person_detected,
                        "frame": self.latest_frame,
                        "timestamp": state.timestamp,
                    }
                )
                return

            for person_box in person_boxes:
                x1, y1, x2, y2 = person_box
                person_crop = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
                face_result = self._extract_face_roi(person_crop)
                if face_result is None:
                    continue
                face_roi, face_box = face_result
                emotion, confidence, probabilities = self._predict_face(face_roi)
                absolute_box = (x1 + face_box[0], y1 + face_box[1], x1 + face_box[2], y1 + face_box[3])
                state = self._set_overlay_state(
                    emotion=emotion,
                    confidence=confidence,
                    probabilities=probabilities,
                    bounding_box=absolute_box,
                    person_detected=True,
                )
                self.output_queue.put(
                    {
                        "modality": "face",
                        "emotion": state.emotion,
                        "confidence": state.confidence,
                        "probabilities": state.probabilities,
                        "bounding_box": state.bounding_box,
                        "person_detected": state.person_detected,
                        "frame": self.latest_frame,
                        "timestamp": state.timestamp,
                    }
                )
                return

            state = self._set_overlay_state(
                emotion=None,
                confidence=0.0,
                probabilities=None,
                bounding_box=person_boxes[0],
                person_detected=True,
            )
            self.output_queue.put(
                {
                    "modality": "face",
                    "emotion": state.emotion,
                    "confidence": state.confidence,
                    "probabilities": state.probabilities,
                    "bounding_box": state.bounding_box,
                    "person_detected": state.person_detected,
                    "frame": self.latest_frame,
                    "timestamp": state.timestamp,
                }
            )
        except Exception:
            LOGGER.exception("Face inference on sampled frame failed.")
        finally:
            with self._state_lock:
                self._inference_in_flight = False

    def _maybe_schedule_inference(self, frame: np.ndarray) -> None:
        """Dispatch inference on every Nth frame when no prior job is still running."""
        self._frame_counter += 1
        if self._frame_counter % self.config.ui.process_every_n_frames != 0:
            return
        with self._state_lock:
            if self._inference_in_flight:
                return
            self._inference_in_flight = True
        threading.Thread(target=self._process_frame, args=(frame.copy(),), daemon=True).start()

    def run(self) -> None:
        """Capture webcam frames and emit face emotion predictions."""
        try:
            self.capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not self.capture.isOpened():
                raise RuntimeError(f"Unable to open camera index {self.camera_index}.")
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            LOGGER.info("Face inference worker started with camera index %d.", self.camera_index)
            while not self.stop_event.is_set():
                success, frame = self.capture.read()
                if not success:
                    time.sleep(0.05)
                    continue
                if self.config.ui.unmirror_webcam_feed:
                    frame = cv2.flip(frame, 1)
                self._maybe_schedule_inference(frame)
                annotated = self._annotate_frame(frame, self.latest_state)
                self._update_latest_frame(annotated)
                time.sleep(0.001)
        except Exception:
            LOGGER.exception("Face inference worker encountered an error.")
        finally:
            if self.capture is not None:
                self.capture.release()
            self.face_detector.close()
            LOGGER.info("Face inference worker stopped.")
