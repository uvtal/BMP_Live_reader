"""Timing analysis: convert detected onsets into deviation measurements.

Mode A (reference grid, adaptive)
---------------------------------
The user picks a target BPM, but the grid is *not* locked to it. The
target is shown in the UI as a goal; the deviation analysis fits a line
through the most recent hits via least squares and reports each hit's
residual:

    deviation_ms = (onset_time - line_fit(index)) * 1000

A perfectly steady source at any tempo (even one that doesn't match the
typed target) reads ~0 deviation, because the fit's slope tracks the
source's actual period. Single off-beats stick out as residual peaks.
The :attr:`current_bpm` of :class:`AdaptiveGrid` is the slope of that
fit converted back to BPM, so the live readout shows what you're
actually playing while the typed target stays as a reference.

A simpler strict variant, :class:`ReferenceGrid`, anchors a fixed-period
grid to the first onset and is kept for offline analysis where any
tempo mismatch must be visible as accumulated drift.

Mode B (free / self-consistency)
--------------------------------
No target is set. We infer the player's tempo from a rolling median of
recent inter-onset intervals (median is robust to outliers) and report
each new hit's deviation as the difference between *its* IOI and the
rolling reference IOI:

    deviation_ms = (current_ioi - rolling_median_ioi) * 1000

Positive = this hit was slower than the rolling average (you slowed
down); negative = faster (you sped up). The :attr:`current_bpm`
attribute exposes the rolling-median BPM for big readouts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TimingEvent:
    """One detected hit, annotated with timing-deviation analysis."""

    index: int                  # 0-based hit count in the session
    time_s: float               # raw onset time (audio-stream time)
    expected_s: float | None    # expected grid time, if known
    deviation_ms: float | None  # signed deviation; +late, -early
    instantaneous_bpm: float | None


class ReferenceGrid:
    """Mode A grid anchored to the first onset.

    Each call to :meth:`process` returns a :class:`TimingEvent` for the
    given onset, with deviation measured against the nearest grid point.
    """

    def __init__(self, target_bpm: float) -> None:
        if target_bpm <= 0:
            raise ValueError("target_bpm must be positive")
        self.target_bpm = target_bpm
        self.period_s = 60.0 / target_bpm
        self._anchor_time: float | None = None
        self._count = 0
        self._prev_time: float | None = None

    @property
    def is_anchored(self) -> bool:
        return self._anchor_time is not None

    def reset(self) -> None:
        self._anchor_time = None
        self._count = 0
        self._prev_time = None

    def process(self, onset_time_s: float) -> TimingEvent:
        index = self._count
        self._count += 1

        if self._anchor_time is None:
            self._anchor_time = onset_time_s
            event = TimingEvent(
                index=index,
                time_s=onset_time_s,
                expected_s=onset_time_s,
                deviation_ms=0.0,
                instantaneous_bpm=None,
            )
        else:
            # Nearest grid point to the onset.
            elapsed = onset_time_s - self._anchor_time
            n = round(elapsed / self.period_s)
            expected = self._anchor_time + n * self.period_s
            deviation_ms = (onset_time_s - expected) * 1000.0
            ioi = (onset_time_s - self._prev_time) if self._prev_time is not None else None
            ibpm = (60.0 / ioi) if ioi and ioi > 0 else None
            event = TimingEvent(
                index=index,
                time_s=onset_time_s,
                expected_s=expected,
                deviation_ms=deviation_ms,
                instantaneous_bpm=ibpm,
            )

        self._prev_time = onset_time_s
        return event


class AdaptiveGrid:
    """Reference-mode analyzer with a tempo that adapts to recent hits.

    The user's typed ``target_bpm`` is informational only: it's exposed
    so the UI can display it next to the live ``current_bpm``, and used
    to seed the BPM readout before the rolling fit has any data. Once
    two or more hits are in the window, ``current_bpm`` is the slope of
    a least-squares line through ``(index, time)`` pairs in the window,
    converted to BPM.

    Each hit's reported deviation is its residual against that fit, in
    milliseconds. A perfectly steady source at any tempo reads ~0
    deviation; a single off-beat shows up as a residual spike.
    """

    def __init__(self, target_bpm: float, window: int = 16) -> None:
        if target_bpm <= 0:
            raise ValueError("target_bpm must be positive")
        if window < 4:
            raise ValueError("window must be >= 4 for a meaningful fit")
        self.target_bpm = target_bpm
        self.target_period_s = 60.0 / target_bpm
        self.window = window
        self._times: deque[float] = deque(maxlen=window)
        self._indices: deque[int] = deque(maxlen=window)
        self._count = 0
        self._current_bpm: float | None = None
        self._prev_time: float | None = None

    @property
    def current_bpm(self) -> float | None:
        return self._current_bpm

    @property
    def is_warmed_up(self) -> bool:
        # Three points is the minimum where the fit can produce a
        # non-trivial residual (two points fit exactly).
        return len(self._times) >= 3

    def reset(self) -> None:
        self._times.clear()
        self._indices.clear()
        self._count = 0
        self._current_bpm = None
        self._prev_time = None

    def process(self, onset_time_s: float) -> TimingEvent:
        index = self._count
        self._count += 1

        self._indices.append(index)
        self._times.append(onset_time_s)

        # 0 or 1 prior hits: the fit is degenerate (a line through one
        # or two points has zero residual). Report 0 deviation and let
        # the BPM readout fall back to the typed target.
        if len(self._times) < 2:
            self._prev_time = onset_time_s
            return TimingEvent(
                index=index,
                time_s=onset_time_s,
                expected_s=onset_time_s,
                deviation_ms=0.0,
                instantaneous_bpm=None,
            )

        ns = np.asarray(self._indices, dtype=np.float64)
        ts = np.asarray(self._times, dtype=np.float64)
        # t = intercept + slope * index, where slope is the period in seconds.
        slope, intercept = np.polyfit(ns, ts, 1)
        expected = float(intercept + slope * index)
        deviation_ms = (onset_time_s - expected) * 1000.0

        if slope > 0:
            self._current_bpm = 60.0 / float(slope)

        ioi = (onset_time_s - self._prev_time) if self._prev_time is not None else None
        ibpm = (60.0 / ioi) if ioi and ioi > 0 else None
        self._prev_time = onset_time_s

        return TimingEvent(
            index=index,
            time_s=onset_time_s,
            expected_s=expected,
            deviation_ms=deviation_ms,
            instantaneous_bpm=ibpm,
        )


class FreeAnalyzer:
    """Mode B: tempo inferred from a rolling median of recent IOIs.

    The "current" BPM is the median over the last ``window`` IOIs
    (default 8). Each new hit's deviation is reported as the signed
    difference (in ms) between its IOI and the rolling median IOI.

    The first two onsets are needed before any deviation is reported:
    the first sets ``_prev_time``, the second produces the first IOI
    which becomes the initial reference.
    """

    def __init__(self, window: int = 8) -> None:
        if window < 2:
            raise ValueError("window must be >= 2")
        self.window = window
        self._iois: deque[float] = deque(maxlen=window)
        self._prev_time: float | None = None
        self._count = 0
        self._current_bpm: float | None = None

    @property
    def current_bpm(self) -> float | None:
        return self._current_bpm

    @property
    def is_warmed_up(self) -> bool:
        return self._current_bpm is not None

    def reset(self) -> None:
        self._iois.clear()
        self._prev_time = None
        self._count = 0
        self._current_bpm = None

    def process(self, onset_time_s: float) -> TimingEvent:
        index = self._count
        self._count += 1

        if self._prev_time is None:
            self._prev_time = onset_time_s
            return TimingEvent(
                index=index,
                time_s=onset_time_s,
                expected_s=None,
                deviation_ms=None,
                instantaneous_bpm=None,
            )

        ioi = onset_time_s - self._prev_time
        instantaneous_bpm = (60.0 / ioi) if ioi > 0 else None

        if self._iois:
            ref_ioi = float(np.median(self._iois))
            deviation_ms = (ioi - ref_ioi) * 1000.0
        else:
            deviation_ms = None

        self._iois.append(ioi)
        if self._iois:
            self._current_bpm = 60.0 / float(np.median(self._iois))

        self._prev_time = onset_time_s
        return TimingEvent(
            index=index,
            time_s=onset_time_s,
            expected_s=None,
            deviation_ms=deviation_ms,
            instantaneous_bpm=instantaneous_bpm,
        )
