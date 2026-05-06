"""Main GUI window.

Minimal layout: top control bar, big BPM readout + deviation bar,
scrolling deviation plot, stats footer. Mode A uses a target BPM grid
anchored to the first hit. Mode B (Free) infers tempo from a rolling
median of inter-onset intervals and reports each hit's deviation
against that.
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from .analyze import AdaptiveGrid, FreeAnalyzer, TimingEvent
from .audio import AudioConfig
from .config import DEFAULT_CONFIG_PATH, load_config, save_config
from .detect import DetectorParams, Onset
from .widgets import DeviationBar
from .worker import DetectionWorker, WorkerThread


VISIBLE_HITS = 64                # how many hits the scrolling plot shows
DEVIATION_LIMIT_MS = 80.0        # initial y-axis range
WARNING_BAND_MS = 30.0           # visual band shown around 0


MODE_REFERENCE = "reference"
MODE_FREE = "free"


class MainWindow(QMainWindow):
    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        super().__init__()
        self.setWindowTitle("Drumming - Beatcheck")
        self.resize(1000, 680)

        self.config_path = Path(config_path)
        self.config = load_config(self.config_path)

        self._worker: DetectionWorker | None = None
        self._thread: WorkerThread | None = None
        self._analyzer: AdaptiveGrid | FreeAnalyzer | None = None
        self._mode: str = MODE_REFERENCE
        self._target_bpm: float = self.config.reference.target_bpm
        self._events: deque[TimingEvent] = deque(maxlen=10_000)

        self._build_ui()
        self._configure_plot()
        self._on_mode_changed()
        self._update_button_states(running=False)

    # ----- layout ---------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        layout.addLayout(self._build_top_bar())
        layout.addLayout(self._build_bpm_panel())
        layout.addWidget(self._build_plot(), stretch=1)
        layout.addWidget(self._build_stats_footer())

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready.")

    def _build_top_bar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(12)

        bar.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Reference BPM", userData=MODE_REFERENCE)
        self.mode_combo.addItem("Free / self-consistency", userData=MODE_FREE)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        bar.addWidget(self.mode_combo)

        bar.addSpacing(16)

        self.bpm_label = QLabel("Target BPM:")
        bar.addWidget(self.bpm_label)
        self.bpm_spin = QDoubleSpinBox()
        self.bpm_spin.setRange(20.0, 300.0)
        self.bpm_spin.setDecimals(1)
        self.bpm_spin.setSingleStep(1.0)
        self.bpm_spin.setValue(self.config.reference.target_bpm)
        self.bpm_spin.setSuffix(" BPM")
        bar.addWidget(self.bpm_spin)

        bar.addStretch(1)

        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self._on_start_clicked)
        bar.addWidget(self.start_button)

        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self._on_stop_clicked)
        bar.addWidget(self.stop_button)

        return bar

    def _build_bpm_panel(self) -> QHBoxLayout:
        panel = QHBoxLayout()
        panel.setContentsMargins(0, 0, 0, 0)
        panel.setSpacing(20)

        self.bpm_caption = QLabel("Target")
        self.bpm_caption.setStyleSheet("color: #aaa; font-size: 10pt;")
        self.bpm_value = QLabel("--.- BPM")
        big = QFont()
        big.setPointSize(28)
        big.setBold(True)
        self.bpm_value.setFont(big)
        self.bpm_value.setMinimumWidth(220)
        bpm_box = QVBoxLayout()
        bpm_box.setSpacing(0)
        bpm_box.addWidget(self.bpm_caption)
        bpm_box.addWidget(self.bpm_value)
        panel.addLayout(bpm_box)

        self.deviation_bar = DeviationBar()
        panel.addWidget(self.deviation_bar, stretch=1)
        return panel

    def _build_plot(self) -> pg.PlotWidget:
        pg.setConfigOptions(antialias=True, background="#101418", foreground="#dcdcdc")
        self.plot = pg.PlotWidget()
        self.plot.setLabel("left", "Deviation", units="ms")
        self.plot.setLabel("bottom", "Hit number")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setYRange(-DEVIATION_LIMIT_MS, DEVIATION_LIMIT_MS)
        return self.plot

    def _build_stats_footer(self) -> QWidget:
        wrapper = QWidget()
        layout = QHBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(24)

        big = QFont()
        big.setPointSize(11)
        big.setBold(True)

        self.label_count = QLabel("Hits: 0")
        self.label_mean = QLabel("Mean: -")
        self.label_std = QLabel("Std dev: -")
        self.label_tendency = QLabel("Tendency: -")

        for lbl in (self.label_count, self.label_mean,
                    self.label_std, self.label_tendency):
            lbl.setFont(big)
            layout.addWidget(lbl)
        layout.addStretch(1)
        return wrapper

    # ----- plot setup -----------------------------------------------------

    def _configure_plot(self) -> None:
        zero = pg.InfiniteLine(angle=0, pos=0,
                               pen=pg.mkPen("#666666", width=1, style=Qt.PenStyle.DashLine))
        self.plot.addItem(zero)

        self._tolerance_band = pg.LinearRegionItem(
            values=(-WARNING_BAND_MS, WARNING_BAND_MS),
            orientation="horizontal",
            brush=pg.mkBrush(50, 200, 120, 25),
            movable=False,
        )
        self._tolerance_band.setZValue(-10)
        self.plot.addItem(self._tolerance_band)

        # Single PlotDataItem (line + markers) avoids the pyqtgraph 0.14
        # bug where toggling the right-click "Average" menu item raises
        # KeyError: 'stepMode' on PlotCurveItem.
        self._curve = self.plot.plot(
            [], [],
            pen=pg.mkPen("#5dd3ff", width=1),
            symbol="o",
            symbolSize=8,
            symbolPen=pg.mkPen("#5dd3ff"),
            symbolBrush=pg.mkBrush("#5dd3ff"),
        )

    # ----- mode handling --------------------------------------------------

    def _on_mode_changed(self) -> None:
        mode = self.mode_combo.currentData()
        if mode is None:
            return
        self._mode = mode
        if mode == MODE_REFERENCE:
            self.bpm_label.setText("Target BPM:")
            self.bpm_label.setVisible(True)
            self.bpm_spin.setVisible(True)
            self.bpm_caption.setText(f"Current (target {self.bpm_spin.value():.1f} BPM)")
            self.bpm_value.setText(f"{self.bpm_spin.value():.1f} BPM")
            self.deviation_bar.set_labels("EARLY", "LATE")
        else:
            self.bpm_label.setVisible(False)
            self.bpm_spin.setVisible(False)
            self.bpm_caption.setText("Current")
            self.bpm_value.setText("--.- BPM")
            self.deviation_bar.set_labels("FASTER", "SLOWER")
        self.deviation_bar.set_value(None)

    # ----- worker control -------------------------------------------------

    def _on_start_clicked(self) -> None:
        if self._thread is not None:
            return

        if self._mode == MODE_REFERENCE:
            target_bpm = float(self.bpm_spin.value())
            self.config.reference.target_bpm = target_bpm
            self._target_bpm = target_bpm
            save_config(self.config, self.config_path)
            self._analyzer = AdaptiveGrid(target_bpm)
            self.bpm_caption.setText(f"Current (target {target_bpm:.1f} BPM)")
            self.bpm_value.setText(f"{target_bpm:.1f} BPM")
            status_msg = (f"Listening (target {target_bpm:.1f} BPM). "
                          f"Tempo adapts to your hits; deviation shows "
                          f"jitter around your steady rhythm.")
        else:
            self._analyzer = FreeAnalyzer(window=8)
            self.bpm_value.setText("--.- BPM")
            status_msg = ("Listening (free mode). Tempo will be inferred "
                          "from your first few hits.")

        self._events.clear()
        self.deviation_bar.set_value(None)
        self._refresh_plot()
        self._refresh_stats()

        audio_config = AudioConfig(
            samplerate=self.config.audio.samplerate,
            blocksize=self.config.audio.blocksize,
            channels=1,
            device=self.config.audio.device,
        )
        detector_params = DetectorParams(
            samplerate=self.config.audio.samplerate,
            noise_floor_db=self.config.detection.noise_floor_db,
            threshold_factor=self.config.detection.threshold_factor,
            min_interval_ms=self.config.detection.min_interval_ms,
        )

        self._worker = DetectionWorker(audio_config, detector_params)
        self._worker.onset_detected.connect(self._on_onset)
        self._worker.error.connect(self._on_worker_error)
        self._worker.started_listening.connect(
            lambda: self.statusBar().showMessage(status_msg))
        self._worker.stopped_listening.connect(
            lambda: self.statusBar().showMessage("Stopped."))

        self._thread = WorkerThread(self._worker)
        self._thread.start()

        self._update_button_states(running=True)

    def _on_stop_clicked(self) -> None:
        if self._thread is None:
            return
        self._thread.stop_and_wait()
        self._thread = None
        self._worker = None
        self._update_button_states(running=False)

    def _update_button_states(self, *, running: bool) -> None:
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        self.bpm_spin.setEnabled(not running)
        self.mode_combo.setEnabled(not running)

    # ----- worker callbacks -----------------------------------------------

    @pyqtSlot(object)
    def _on_onset(self, onset: Onset) -> None:
        if self._analyzer is None:
            return
        event = self._analyzer.process(onset.time_s)
        self._events.append(event)

        if isinstance(self._analyzer, (AdaptiveGrid, FreeAnalyzer)):
            cur = self._analyzer.current_bpm
            if cur is not None:
                self.bpm_value.setText(f"{cur:.1f} BPM")

        if event.deviation_ms is not None:
            self.deviation_bar.set_value(event.deviation_ms)

        self._refresh_plot()
        self._refresh_stats()

    @pyqtSlot(str)
    def _on_worker_error(self, message: str) -> None:
        self.statusBar().showMessage(f"Audio error: {message}")
        self._on_stop_clicked()

    # ----- view updates ---------------------------------------------------

    def _refresh_plot(self) -> None:
        events = [e for e in self._events if e.deviation_ms is not None
                  and e.index > 0]
        if not events:
            self._curve.setData([], [])
            return

        events = events[-VISIBLE_HITS:]
        xs = np.fromiter((e.index for e in events), dtype=np.float64, count=len(events))
        ys = np.fromiter((e.deviation_ms for e in events), dtype=np.float64, count=len(events))

        self._curve.setData(xs, ys)

        x_max = float(xs[-1])
        x_min = max(1.0, x_max - VISIBLE_HITS + 1)
        self.plot.setXRange(x_min, max(x_max + 0.5, x_min + 5), padding=0)

        peak = float(np.max(np.abs(ys)))
        if peak > DEVIATION_LIMIT_MS:
            limit = peak * 1.1
            self.plot.setYRange(-limit, limit)
            self.deviation_bar.set_max(limit)

    def _refresh_stats(self) -> None:
        events = [e for e in self._events if e.deviation_ms is not None
                  and e.index > 0]
        n_total = len(self._events)
        self.label_count.setText(f"Hits: {n_total}")

        if not events:
            self.label_mean.setText("Mean: -")
            self.label_std.setText("Std dev: -")
            self.label_tendency.setText("Tendency: -")
            return

        deviations = np.array([e.deviation_ms for e in events])
        mean = float(np.mean(deviations))
        std = float(np.std(deviations))

        self.label_mean.setText(f"Mean: {mean:+.1f} ms")
        self.label_std.setText(f"Std dev: {std:.1f} ms")

        if std < 8:
            tendency = "Very steady"
        elif std < 20:
            tendency = "Steady"
        elif std < 40:
            tendency = "A bit shaky"
        else:
            tendency = "Wobbly"

        # In Reference mode, append how far the player's actual tempo
        # has settled from the typed target.
        if self._mode == MODE_REFERENCE and isinstance(self._analyzer, AdaptiveGrid):
            current = self._analyzer.current_bpm
            if current is not None:
                diff = current - self._target_bpm
                if abs(diff) >= 0.3:
                    sign = "+" if diff > 0 else ""
                    tendency = f"{tendency} ({sign}{diff:.1f} BPM vs target)"

        self.label_tendency.setText(f"Tendency: {tendency}")

    # ----- lifecycle ------------------------------------------------------

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._on_stop_clicked()
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> int:
    app = QApplication(argv if argv is not None else sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
