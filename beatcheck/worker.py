"""Background worker that runs audio capture + onset detection.

Lives in a Qt ``QThread`` so the audio queue can be drained without
blocking the UI thread. Each detected onset is emitted as a Qt signal
the main window can connect to.
"""

from __future__ import annotations

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from .audio import AudioConfig, AudioInput
from .detect import DetectorParams, OnsetDetector, Onset


class DetectionWorker(QObject):
    """Runs in its own thread; emits ``onset_detected`` per hit."""

    onset_detected = pyqtSignal(object)   # emits Onset instances
    error = pyqtSignal(str)
    started_listening = pyqtSignal()
    stopped_listening = pyqtSignal()

    def __init__(self, audio_config: AudioConfig,
                 detector_params: DetectorParams) -> None:
        super().__init__()
        self._audio_config = audio_config
        self._detector_params = detector_params
        self._running = False

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        self._running = True
        try:
            with AudioInput(self._audio_config) as mic:
                detector = OnsetDetector(self._detector_params)
                self.started_listening.emit()
                while self._running:
                    block = mic.get_block(timeout=0.25)
                    if block is None:
                        continue
                    for onset in detector.process(block):
                        self.onset_detected.emit(onset)
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            self.stopped_listening.emit()


class WorkerThread(QThread):
    """A QThread wrapper that owns the worker's event loop."""

    def __init__(self, worker: DetectionWorker) -> None:
        super().__init__()
        self._worker = worker
        self._worker.moveToThread(self)
        self.started.connect(self._worker.run)

    def stop_and_wait(self, timeout_ms: int = 2000) -> None:
        self._worker.stop()
        if not self.wait(timeout_ms):
            self.terminate()
            self.wait()
