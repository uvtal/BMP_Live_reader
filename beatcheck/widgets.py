"""Custom Qt widgets used by the main window."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QWidget


class DeviationBar(QWidget):
    """Horizontal bar that visualises a single signed deviation.

    Centre = 0 ms. Right of centre = late / slower; left = early /
    faster. Filled bar grows from the centre toward the indicated side
    and recolours at +/-10, +/-30, and beyond, matching the plot's
    tolerance band convention.
    """

    COLOR_OK = QColor("#5dd3ff")
    COLOR_WARN = QColor("#f0c050")
    COLOR_BAD = QColor("#e06070")
    COLOR_TRACK = QColor("#202833")
    COLOR_TOLERANCE = QColor(50, 200, 120, 60)
    COLOR_CENTER = QColor("#888888")
    COLOR_TEXT = QColor("#dcdcdc")
    COLOR_VALUE = QColor("#ffffff")

    def __init__(self, max_ms: float = 80.0,
                 tolerance_ms: float = 30.0,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.max_ms = max_ms
        self.tolerance_ms = tolerance_ms
        self._value_ms: float | None = None
        self._left_label = "FASTER"
        self._right_label = "SLOWER"
        self.setMinimumHeight(56)
        self.setMinimumWidth(420)

    def set_value(self, value_ms: float | None) -> None:
        self._value_ms = value_ms
        self.update()

    def set_labels(self, left: str, right: str) -> None:
        self._left_label = left
        self._right_label = right
        self.update()

    def set_max(self, max_ms: float) -> None:
        if max_ms <= 0:
            return
        self.max_ms = max_ms
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        track_height = 18
        track_y = (h - track_height) / 2 + 4
        center_x = w / 2.0
        usable_half = (w - 12) / 2.0

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self.COLOR_TRACK)
        painter.drawRoundedRect(QRectF(6, track_y, w - 12, track_height), 4, 4)

        tol_w = min(usable_half, (self.tolerance_ms / self.max_ms) * usable_half)
        painter.setBrush(self.COLOR_TOLERANCE)
        painter.drawRect(QRectF(center_x - tol_w, track_y, tol_w * 2, track_height))

        if self._value_ms is not None:
            clamped = max(-self.max_ms, min(self.max_ms, self._value_ms))
            frac = clamped / self.max_ms
            target_x = center_x + frac * usable_half

            magnitude = abs(self._value_ms)
            if magnitude < 10:
                color = self.COLOR_OK
            elif magnitude < self.tolerance_ms:
                color = self.COLOR_WARN
            else:
                color = self.COLOR_BAD
            painter.setBrush(color)
            if target_x >= center_x:
                painter.drawRect(QRectF(center_x, track_y,
                                        target_x - center_x, track_height))
            else:
                painter.drawRect(QRectF(target_x, track_y,
                                        center_x - target_x, track_height))

        painter.setPen(QPen(self.COLOR_CENTER, 2))
        painter.drawLine(QPointF(center_x, track_y - 3),
                         QPointF(center_x, track_y + track_height + 3))

        painter.setPen(self.COLOR_TEXT)
        small = QFont(painter.font())
        small.setPointSize(8)
        painter.setFont(small)
        painter.drawText(QRectF(0, h - 16, w / 2 - 4, 14),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         f"{self._left_label}  -{self.max_ms:.0f} ms")
        painter.drawText(QRectF(w / 2 + 4, h - 16, w / 2 - 4, 14),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                         f"+{self.max_ms:.0f} ms  {self._right_label}")

        painter.setPen(self.COLOR_VALUE)
        big = QFont(painter.font())
        big.setPointSize(11)
        big.setBold(True)
        painter.setFont(big)
        if self._value_ms is None:
            label = "-"
        else:
            label = f"{self._value_ms:+.1f} ms"
        painter.drawText(QRectF(0, 0, w, 18),
                         Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter,
                         label)
