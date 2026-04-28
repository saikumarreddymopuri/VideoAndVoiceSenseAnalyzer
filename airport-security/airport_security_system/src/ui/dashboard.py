"""Browser dashboard server for the airport security system."""

from __future__ import annotations

import queue
import socket
import threading
import time
import webbrowser
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from src.fusion.emotion_fusion import EmotionFusionEngine, FusionResult, ModalityReading, ThreatLevel
from src.inference.face_inference import FaceInferenceWorker
from src.inference.voice_inference import VoiceInferenceWorker
from utils.config import CONFIG, AppConfig
from utils.logger import get_logger


LOGGER = get_logger(__name__)


@dataclass
class AlertEntry:
    """Compact alert row for the browser UI."""

    timestamp: str
    threat_level: str
    face_emotion: str
    voice_emotion: str


@dataclass
class SessionEvidence:
    """One probability observation collected during a live session."""

    probabilities: np.ndarray
    confidence: float
    timestamp: float
    threat_score: float = 0.0


class DashboardRuntime:
    """Owns the live workers and shared state for the browser dashboard."""

    def __init__(self, config: AppConfig = CONFIG) -> None:
        """Initialize runtime state and worker handles."""
        self.config = config
        self.result_queue: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self.fusion_engine = EmotionFusionEngine(config=config)
        self.face_worker: Optional[FaceInferenceWorker] = None
        self.voice_worker: Optional[VoiceInferenceWorker] = None
        self.consumer_thread: Optional[threading.Thread] = None
        self.consumer_stop_event = threading.Event()
        self.server: Optional[uvicorn.Server] = None
        self.state_lock = threading.Lock()
        self.session_lock = threading.Lock()
        self.session_timer: Optional[threading.Timer] = None
        self.running = False
        self.camera_index = 0
        self.microphone_index: Optional[int] = None
        self.auto_session_started = False
        self.session_status = "Waiting For Session"
        self.session_started_at: Optional[float] = None
        self.session_completed_at: Optional[float] = None
        self.completed_sessions = 0
        self.current_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        neutral_probs = np.zeros(len(config.datasets.emotions), dtype=np.float32)
        neutral_probs[list(config.datasets.emotions).index("Neutral")] = 1.0
        self.face_state: dict[str, Any] = {
            "emotion": None,
            "confidence": 0.0,
            "probabilities": np.zeros(len(config.datasets.emotions), dtype=np.float32),
            "person_detected": False,
            "bounding_box": None,
        }
        self.voice_state: dict[str, Any] = {
            "emotion": None,
            "confidence": 0.0,
            "probabilities": np.zeros(len(config.datasets.emotions), dtype=np.float32),
            "waveform": np.zeros(320, dtype=np.float32),
            "spectrogram": np.zeros((48, 96), dtype=np.float32),
        }
        self.face_reading: Optional[ModalityReading] = None
        self.voice_reading: Optional[ModalityReading] = None
        self.fusion_state = FusionResult(
            fused_emotion="Neutral",
            fused_confidence=1.0,
            fused_probabilities=neutral_probs,
            threat_score=0.0,
            threat_level=ThreatLevel.LOW,
        )
        self.alerts: deque[AlertEntry] = deque(maxlen=10)
        self.face_session_evidence: list[SessionEvidence] = []
        self.voice_session_evidence: list[SessionEvidence] = []
        self.fused_session_evidence: list[SessionEvidence] = []

    def attach_server(self, server: uvicorn.Server) -> None:
        """Store the active server instance for shutdown control."""
        self.server = server

    def request_server_stop(self) -> None:
        """Request a graceful server stop."""
        if self.server is not None:
            self.server.should_exit = True

    def _start_consumer_if_needed(self) -> None:
        """Start the background result consumer."""
        if self.consumer_thread is not None and self.consumer_thread.is_alive():
            return
        self.consumer_stop_event.clear()
        self.consumer_thread = threading.Thread(target=self._consume_results, daemon=True)
        self.consumer_thread.start()

    def _reset_session_evidence(self) -> None:
        """Reset all accumulated evidence for the next timed session."""
        with self.state_lock:
            self.face_session_evidence = []
            self.voice_session_evidence = []
            self.fused_session_evidence = []

    def _append_evidence(
        self,
        store: list[SessionEvidence],
        probabilities: Optional[np.ndarray],
        confidence: float,
        threat_score: float = 0.0,
    ) -> None:
        """Append a probability observation to the active session evidence."""
        if probabilities is None:
            return
        store.append(
            SessionEvidence(
                probabilities=probabilities.astype(np.float32).copy(),
                confidence=float(confidence),
                timestamp=time.time(),
                threat_score=float(threat_score),
            )
        )

    def _aggregate_evidence(self, evidence: list[SessionEvidence]) -> Optional[np.ndarray]:
        """Aggregate session evidence into a robust probability vector."""
        if not evidence:
            return None
        filtered = [item for item in evidence if item.confidence >= self.config.ui.session_min_confidence]
        active = filtered if filtered else evidence
        if not active:
            return None
        total = len(active)
        weights = []
        vectors = []
        for index, item in enumerate(active):
            recency_position = index / max(total - 1, 1)
            recency_weight = 1.0 + (self.config.ui.session_recency_bias * recency_position)
            confidence_weight = max(item.confidence, self.config.ui.session_min_confidence)
            weights.append(confidence_weight * recency_weight)
            vectors.append(item.probabilities)
        aggregated = np.average(
            np.stack(vectors, axis=0).astype(np.float32),
            axis=0,
            weights=np.asarray(weights, dtype=np.float32),
        )
        aggregated = aggregated / np.clip(aggregated.sum(), a_min=1e-6, a_max=None)
        return aggregated.astype(np.float32)

    def _combine_modalities(
        self,
        face_probabilities: Optional[np.ndarray],
        voice_probabilities: Optional[np.ndarray],
    ) -> np.ndarray:
        """Combine already-aggregated modality probabilities using fusion weights."""
        if face_probabilities is not None and voice_probabilities is not None:
            combined = self.config.fusion.face_weight * face_probabilities + self.config.fusion.voice_weight * voice_probabilities
        elif face_probabilities is not None:
            combined = face_probabilities * self.config.fusion.single_modality_penalty
        elif voice_probabilities is not None:
            combined = voice_probabilities * self.config.fusion.single_modality_penalty
        else:
            combined = np.zeros(len(self.config.datasets.emotions), dtype=np.float32)
            combined[list(self.config.datasets.emotions).index("Neutral")] = 1.0
        combined = combined.astype(np.float32)
        combined = combined / np.clip(combined.sum(), a_min=1e-6, a_max=None)
        return combined

    def _build_reading(self, probabilities: Optional[np.ndarray]) -> Optional[ModalityReading]:
        """Create a modality reading from aggregated probabilities."""
        if probabilities is None:
            return None
        label_index = int(np.argmax(probabilities))
        return ModalityReading(
            emotion=self.config.datasets.emotions[label_index],
            confidence=float(probabilities[label_index]),
            probabilities=probabilities.astype(np.float32),
        )

    def _session_risk_summary(self, base_result: FusionResult) -> tuple[float, ThreatLevel]:
        """Compute a conservative session-level threat score for airport screening."""
        if not self.fused_session_evidence:
            return base_result.threat_score, base_result.threat_level
        scores = np.asarray([item.threat_score for item in self.fused_session_evidence], dtype=np.float32)
        weights = np.asarray(
            [max(item.confidence, self.config.ui.session_min_confidence) for item in self.fused_session_evidence],
            dtype=np.float32,
        )
        top_count = max(1, int(np.ceil(len(scores) * self.config.ui.session_top_risk_fraction)))
        top_indices = np.argsort(scores)[-top_count:]
        sustained_score = float(np.average(scores[top_indices], weights=weights[top_indices]))
        peak_score = float(scores.max())
        conservative_score = (
            self.config.ui.session_sustained_risk_weight * sustained_score
            + self.config.ui.session_peak_risk_weight * peak_score
        )
        final_score = max(base_result.threat_score, conservative_score)
        return final_score, self.fusion_engine.threat_level_for_score(final_score)

    def _freeze_session_summary(self) -> None:
        """Replace live state with a session-level summary when a session ends."""
        face_probabilities = self._aggregate_evidence(self.face_session_evidence)
        voice_probabilities = self._aggregate_evidence(self.voice_session_evidence)
        face_reading = self._build_reading(face_probabilities)
        voice_reading = self._build_reading(voice_probabilities)
        combined = self._combine_modalities(face_probabilities, voice_probabilities)
        base_result = self.fusion_engine.result_from_probabilities(combined)
        threat_score, threat_level = self._session_risk_summary(base_result)
        final_result = FusionResult(
            fused_emotion=base_result.fused_emotion,
            fused_confidence=base_result.fused_confidence,
            fused_probabilities=base_result.fused_probabilities,
            threat_score=threat_score,
            threat_level=threat_level,
        )
        with self.state_lock:
            if face_reading is not None:
                self.face_reading = face_reading
                self.face_state = {
                    **self.face_state,
                    "emotion": face_reading.emotion,
                    "confidence": face_reading.confidence,
                    "probabilities": face_reading.probabilities,
                }
            if voice_reading is not None:
                self.voice_reading = voice_reading
                self.voice_state = {
                    **self.voice_state,
                    "emotion": voice_reading.emotion,
                    "confidence": voice_reading.confidence,
                    "probabilities": voice_reading.probabilities,
                }
            self.fusion_state = final_result

    def _cancel_session_timer(self) -> None:
        """Cancel any active timed session stop."""
        with self.session_lock:
            if self.session_timer is not None:
                self.session_timer.cancel()
                self.session_timer = None

    def _finish_session(self) -> None:
        """Automatically end the active timed session."""
        self.stop_detection(reason="Session Complete - Robust Final Output Frozen")

    def _schedule_session_timeout(self) -> None:
        """Schedule the automatic session end."""
        self._cancel_session_timer()
        timer = threading.Timer(self.config.ui.session_duration_seconds, self._finish_session)
        timer.daemon = True
        with self.session_lock:
            self.session_timer = timer
        timer.start()

    def _cleanup_workers(self) -> None:
        """Stop and dispose worker threads after a startup failure or shutdown."""
        for worker in (self.face_worker, self.voice_worker):
            if worker is not None:
                try:
                    worker.stop()
                except Exception:
                    LOGGER.exception("Failed to stop worker during cleanup.")
        for worker in (self.face_worker, self.voice_worker):
            if worker is not None and worker.is_alive():
                worker.join(timeout=2.0)
        self.face_worker = None
        self.voice_worker = None

    def start_detection(self, auto_started: bool = False) -> bool:
        """Start face and voice workers."""
        if self.running:
            return True
        self._reset_session_evidence()
        self._start_consumer_if_needed()
        try:
            self.face_worker = FaceInferenceWorker(output_queue=self.result_queue, config=self.config, camera_index=self.camera_index)
            self.voice_worker = VoiceInferenceWorker(
                output_queue=self.result_queue,
                config=self.config,
                microphone_device_index=self.microphone_index,
            )
            self.face_worker.start()
            self.voice_worker.start()
            with self.state_lock:
                self.running = True
                self.auto_session_started = self.auto_session_started or auto_started
                self.session_started_at = time.time()
                self.session_completed_at = None
                self.session_status = "Session Running"
            self._schedule_session_timeout()
            LOGGER.info("Browser dashboard started detection threads.")
            return True
        except Exception:
            self._cancel_session_timer()
            self._cleanup_workers()
            with self.state_lock:
                self.running = False
                self.session_started_at = None
                self.session_completed_at = None
                self.session_status = "Unable To Start Session"
            LOGGER.exception("Failed to start browser dashboard detection threads.")
            return False

    def stop_detection(self, reason: str = "Idle") -> None:
        """Stop face and voice workers."""
        self._cancel_session_timer()
        self._cleanup_workers()
        drain_deadline = time.time() + 0.3
        while time.time() < drain_deadline and not self.result_queue.empty():
            time.sleep(0.02)
        if self.face_session_evidence or self.voice_session_evidence or self.fused_session_evidence:
            self._freeze_session_summary()
        with self.state_lock:
            if self.running and reason.startswith("Session Complete"):
                self.completed_sessions += 1
            self.running = False
            self.session_completed_at = time.time()
            self.session_started_at = None
            self.session_status = reason
        LOGGER.info("Browser dashboard stopped detection threads.")

    def shutdown(self) -> None:
        """Shutdown workers and background threads."""
        self.stop_detection()
        self.consumer_stop_event.set()
        if self.consumer_thread is not None and self.consumer_thread.is_alive():
            self.consumer_thread.join(timeout=2.0)

    def update_settings(self, camera_index: int, microphone_index: Optional[int]) -> None:
        """Update camera and microphone indices."""
        self.camera_index = camera_index
        self.microphone_index = microphone_index

    def clear_alerts(self) -> None:
        """Clear alert history in the browser."""
        with self.state_lock:
            self.alerts.clear()

    def set_sensitivity(self, percent: int) -> None:
        """Update the fusion sensitivity scale."""
        self.fusion_engine.set_threshold_scale(percent / 100.0)

    def export_alerts(self) -> Optional[Path]:
        """Create a timestamped export of the alert CSV."""
        if not self.config.paths.alerts_csv.exists():
            return None
        export_path = self.config.paths.logs_dir / f"alerts_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        export_path.write_text(self.config.paths.alerts_csv.read_text(encoding="utf-8"), encoding="utf-8")
        return export_path

    def _downsample_waveform(self, waveform: np.ndarray, target_points: int = 320) -> np.ndarray:
        """Downsample the waveform for browser transport."""
        if waveform.size == 0:
            return np.zeros(target_points, dtype=np.float32)
        if waveform.size <= target_points:
            return np.pad(waveform.astype(np.float32), (0, target_points - waveform.size))
        indices = np.linspace(0, waveform.size - 1, target_points).astype(np.int32)
        return waveform[indices].astype(np.float32)

    def _downsample_spectrogram(self, spectrogram: np.ndarray, rows: int = 48, cols: int = 96) -> np.ndarray:
        """Downsample and normalize the spectrogram for browser drawing."""
        if spectrogram.size == 0:
            return np.zeros((rows, cols), dtype=np.float32)
        row_indices = np.linspace(0, spectrogram.shape[0] - 1, rows).astype(np.int32)
        col_indices = np.linspace(0, spectrogram.shape[1] - 1, cols).astype(np.int32)
        sampled = spectrogram[row_indices][:, col_indices].astype(np.float32)
        sampled -= sampled.min()
        max_value = float(sampled.max()) if sampled.size else 0.0
        if max_value > 0:
            sampled /= max_value
        return sampled

    def _update_fusion(self) -> None:
        """Recompute fusion from the latest modality readings."""
        self.fusion_state = self.fusion_engine.fuse(self.face_reading, self.voice_reading, frame=self.get_latest_frame())
        self._append_evidence(
            self.fused_session_evidence,
            self.fusion_state.fused_probabilities,
            self.fusion_state.fused_confidence,
            threat_score=self.fusion_state.threat_score,
        )
        if self.fusion_state.threat_level in {ThreatLevel.HIGH, ThreatLevel.CRITICAL}:
            self.alerts.appendleft(
                AlertEntry(
                    timestamp=datetime.now().strftime("%H:%M:%S"),
                    threat_level=self.fusion_state.threat_level.value,
                    face_emotion=self.face_state["emotion"] or "",
                    voice_emotion=self.voice_state["emotion"] or "",
                )
            )

    def _consume_results(self) -> None:
        """Consume worker outputs and update browser state."""
        while not self.consumer_stop_event.is_set():
            try:
                item = self.result_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            with self.state_lock:
                if item["modality"] == "face":
                    probabilities = item.get("probabilities")
                    self._append_evidence(
                        self.face_session_evidence,
                        probabilities,
                        float(item.get("confidence", 0.0)),
                    )
                    self.face_state = {
                        "emotion": item.get("emotion"),
                        "confidence": float(item.get("confidence", 0.0)),
                        "probabilities": probabilities if probabilities is not None else np.zeros(len(self.config.datasets.emotions), dtype=np.float32),
                        "person_detected": bool(item.get("person_detected", False)),
                        "bounding_box": item.get("bounding_box"),
                    }
                    self.face_reading = None if probabilities is None else ModalityReading(
                        emotion=item.get("emotion"),
                        confidence=float(item.get("confidence", 0.0)),
                        probabilities=probabilities,
                    )
                    frame = item.get("frame")
                    if frame is not None:
                        self.current_frame = frame.copy()
                elif item["modality"] == "voice":
                    probabilities = item.get("probabilities")
                    self._append_evidence(
                        self.voice_session_evidence,
                        probabilities,
                        float(item.get("confidence", 0.0)),
                    )
                    self.voice_state = {
                        "emotion": item.get("emotion"),
                        "confidence": float(item.get("confidence", 0.0)),
                        "probabilities": probabilities if probabilities is not None else np.zeros(len(self.config.datasets.emotions), dtype=np.float32),
                        "waveform": self._downsample_waveform(item.get("waveform", np.zeros(0, dtype=np.float32))),
                        "spectrogram": self._downsample_spectrogram(item.get("spectrogram", np.zeros((1, 1), dtype=np.float32))),
                    }
                    self.voice_reading = None if probabilities is None else ModalityReading(
                        emotion=item.get("emotion"),
                        confidence=float(item.get("confidence", 0.0)),
                        probabilities=probabilities,
                    )
                self._update_fusion()

    def get_latest_frame(self) -> np.ndarray:
        """Return the most recent annotated frame."""
        if self.face_worker is not None:
            frame = self.face_worker.latest_frame
            if frame.size > 0:
                return frame
        with self.state_lock:
            return self.current_frame.copy()

    def maybe_start_page_session(self) -> None:
        """Start the initial timed session when the page is first opened."""
        if not self.config.ui.auto_start_session_on_page_load:
            return
        with self.state_lock:
            should_start = not self.auto_session_started and not self.running
        if should_start:
            self.start_detection(auto_started=True)

    def _session_seconds_remaining(self) -> int:
        """Return the remaining seconds in the active timed session."""
        with self.state_lock:
            if not self.running or self.session_started_at is None:
                return 0
            elapsed = time.time() - self.session_started_at
        return max(0, int(round(self.config.ui.session_duration_seconds - elapsed)))

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable browser state snapshot."""
        remaining_seconds = self._session_seconds_remaining()
        with self.state_lock:
            return {
                "runtime": {
                    "running": self.running,
                    "camera_index": self.camera_index,
                    "microphone_index": -1 if self.microphone_index is None else self.microphone_index,
                    "status": self.session_status,
                    "remaining_seconds": remaining_seconds,
                    "session_duration_seconds": self.config.ui.session_duration_seconds,
                    "completed_sessions": self.completed_sessions,
                },
                "face": {
                    "emotion": self.face_state["emotion"],
                    "confidence": self.face_state["confidence"],
                    "probabilities": self.face_state["probabilities"].tolist(),
                    "person_detected": self.face_state["person_detected"],
                    "bounding_box": self.face_state["bounding_box"],
                },
                "voice": {
                    "emotion": self.voice_state["emotion"],
                    "confidence": self.voice_state["confidence"],
                    "probabilities": self.voice_state["probabilities"].tolist(),
                    "waveform": self.voice_state["waveform"].tolist(),
                    "spectrogram": self.voice_state["spectrogram"].tolist(),
                },
                "fusion": {
                    "fused_emotion": self.fusion_state.fused_emotion,
                    "fused_confidence": self.fusion_state.fused_confidence,
                    "threat_score": self.fusion_state.threat_score,
                    "threat_level": self.fusion_state.threat_level.value,
                    "probabilities": self.fusion_state.fused_probabilities.tolist(),
                },
                "alerts": [alert.__dict__ for alert in list(self.alerts)],
            }


def _find_available_port(host: str, preferred_port: int, search_span: int) -> int:
    """Find an available TCP port starting at the configured default."""
    for candidate in range(preferred_port, preferred_port + max(search_span, 1)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex((host, candidate)) != 0:
                return candidate
    raise RuntimeError(f"No available port found starting at {preferred_port}.")


def create_app(runtime: DashboardRuntime, config: AppConfig = CONFIG) -> FastAPI:
    """Create the FastAPI app that serves the browser dashboard."""
    app = FastAPI(title="Airport Security Browser Dashboard")
    index_path = Path(__file__).with_name("index.html")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        """Serve the browser dashboard shell."""
        runtime.maybe_start_page_session()
        html = index_path.read_text(encoding="utf-8").replace("__POLL_MS__", str(config.ui.state_poll_interval_ms))
        return HTMLResponse(content=html)

    @app.get("/api/state")
    async def state() -> JSONResponse:
        """Return the latest UI state."""
        return JSONResponse(runtime.snapshot())

    @app.post("/api/control/start")
    async def start() -> JSONResponse:
        """Start live detection."""
        runtime.start_detection()
        return JSONResponse(runtime.snapshot())

    @app.post("/api/control/stop")
    async def stop() -> JSONResponse:
        """Stop live detection."""
        runtime.stop_detection()
        return JSONResponse(runtime.snapshot())

    @app.post("/api/control/sensitivity")
    async def sensitivity(request: Request) -> JSONResponse:
        """Set fusion sensitivity from the browser slider."""
        payload = await request.json()
        runtime.set_sensitivity(int(payload.get("value", 100)))
        return JSONResponse(runtime.snapshot())

    @app.post("/api/settings")
    async def settings(request: Request) -> JSONResponse:
        """Update the selected camera and microphone devices."""
        payload = await request.json()
        camera_index = int(payload.get("camera_index", 0))
        microphone_index = payload.get("microphone_index")
        runtime.update_settings(camera_index=camera_index, microphone_index=None if microphone_index is None else int(microphone_index))
        return JSONResponse(runtime.snapshot())

    @app.post("/api/alerts/clear")
    async def clear_alerts() -> JSONResponse:
        """Clear alert history in the browser."""
        runtime.clear_alerts()
        return JSONResponse(runtime.snapshot())

    @app.get("/api/alerts/export", response_model=None)
    async def export_alerts():
        """Export alerts as a CSV file."""
        export_path = runtime.export_alerts()
        if export_path is None:
            return JSONResponse({"message": "No alerts available yet."}, status_code=404)
        return FileResponse(path=export_path, filename=export_path.name, media_type="text/csv")

    @app.get("/video_feed")
    async def video_feed() -> StreamingResponse:
        """Stream the latest camera frame as MJPEG."""

        def generate() -> Any:
            frame_interval = 1.0 / max(config.ui.video_fps, 1)
            while runtime.server is None or not runtime.server.should_exit:
                frame = runtime.get_latest_frame()
                encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), config.ui.stream_jpeg_quality]
                success, encoded = cv2.imencode(".jpg", frame, encode_params)
                if success:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"
                time.sleep(frame_interval)

        return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

    return app


def launch_dashboard(
    config: AppConfig = CONFIG,
    headless: bool = False,
    auto_start: bool = False,
    auto_close_ms: Optional[int] = None,
) -> int:
    """Launch the local browser dashboard server."""
    config.ensure_directories()
    runtime = DashboardRuntime(config=config)
    port = _find_available_port(config.ui.server_host, config.ui.server_port, config.ui.server_port_search_span)
    app = create_app(runtime=runtime, config=config)
    server = uvicorn.Server(
        uvicorn.Config(
            app=app,
            host=config.ui.server_host,
            port=port,
            log_level="warning",
            access_log=False,
        )
    )
    runtime.attach_server(server)
    if auto_start:
        runtime.start_detection()

    shutdown_timer: Optional[threading.Timer] = None
    browser_timer: Optional[threading.Timer] = None
    if auto_close_ms is not None:
        shutdown_timer = threading.Timer(auto_close_ms / 1000.0, runtime.request_server_stop)
        shutdown_timer.daemon = True
        shutdown_timer.start()

    url = f"http://{config.ui.server_host}:{port}"
    LOGGER.info("Browser dashboard available at %s", url)
    if not headless:
        browser_timer = threading.Timer(1.0, lambda: webbrowser.open(url))
        browser_timer.daemon = True
        browser_timer.start()

    try:
        server.run()
        return 0
    finally:
        if shutdown_timer is not None:
            shutdown_timer.cancel()
        if browser_timer is not None:
            browser_timer.cancel()
        runtime.shutdown()
