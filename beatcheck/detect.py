"""Real-time onset detection tuned for percussion.

Streaming STFT spectral-flux detector with adaptive thresholding and a
refractory window. Designed for sharp transients (practice pad, drums)
but works fine for any percussive source.

Pipeline per audio block:

1. Append samples to an internal ring buffer.
2. While the buffer holds enough samples for the next analysis frame,
   slide forward by ``hop_size`` and compute one FFT frame.
3. For each frame, compute the half-wave-rectified spectral flux
   against the previous frame.
4. Peak-pick: an onset is reported when the *previous* flux value is
   higher than its two neighbours, exceeds the noise floor, and exceeds
   ``threshold_factor`` times the local mean of recent flux values.
5. A refractory window suppresses double-triggers from the same hit.

Onset timestamps are anchored to the audio stream time supplied with
each block, so they line up with anything else timed off the same
``sounddevice`` clock.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, List

import numpy as np

from .audio import AudioBlock


FRAME_SIZE = 1024
HOP_SIZE = 256
LOCAL_MEAN_FRAMES = 32  # ~190 ms history for adaptive threshold at hop=256


@dataclass(frozen=True)
class Onset:
    """A detected hit."""

    time_s: float            # stream time of the onset (seconds)
    strength: float          # spectral flux value at the peak
    rms_dbfs: float          # RMS level of the frame, for diagnostics


@dataclass
class DetectorParams:
    samplerate: int = 44_100
    frame_size: int = FRAME_SIZE
    hop_size: int = HOP_SIZE
    noise_floor_db: float = -50.0   # ignore frames quieter than this
    threshold_factor: float = 2.2   # peak must exceed factor * local mean
    min_interval_ms: float = 50.0   # refractory period


class OnsetDetector:
    """Streaming spectral-flux onset detector.

    Feed it ``AudioBlock`` instances via :meth:`process`; each call
    returns any onsets detected within that block.
    """

    def __init__(self, params: DetectorParams | None = None) -> None:
        self.params = params or DetectorParams()
        p = self.params

        self._window = np.hanning(p.frame_size).astype(np.float32)
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start_time: float | None = None
        # Number of samples since the start of the buffer where the next
        # analysis frame should begin.
        self._next_frame_offset = 0
        self._prev_mag: np.ndarray | None = None

        # Most recent three (flux, time_s, rms_db) frames; we peak-pick
        # the middle one, so we always wait one frame.
        self._recent: Deque[tuple[float, float, float]] = deque(maxlen=3)
        self._flux_history: Deque[float] = deque(maxlen=LOCAL_MEAN_FRAMES)
        self._last_onset_time: float = -np.inf

    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start_time = None
        self._next_frame_offset = 0
        self._prev_mag = None
        self._recent.clear()
        self._flux_history.clear()
        self._last_onset_time = -np.inf

    def process(self, block: AudioBlock) -> List[Onset]:
        """Process one audio block and return any onsets found."""
        p = self.params

        if self._buffer_start_time is None or self._buffer.size == 0:
            self._buffer = block.samples.copy()
            self._buffer_start_time = block.time_s
            self._next_frame_offset = 0
        else:
            self._buffer = np.concatenate([self._buffer, block.samples])

        onsets: List[Onset] = []

        while self._buffer.size - self._next_frame_offset >= p.frame_size:
            start = self._next_frame_offset
            frame = self._buffer[start:start + p.frame_size]
            frame_time = self._buffer_start_time + start / p.samplerate

            windowed = frame * self._window
            spectrum = np.fft.rfft(windowed)
            mag = np.abs(spectrum).astype(np.float32)

            if self._prev_mag is None:
                flux = 0.0
            else:
                diff = mag - self._prev_mag
                # half-wave rectified: only rising energy contributes
                np.maximum(diff, 0.0, out=diff)
                flux = float(diff.sum())
            self._prev_mag = mag

            rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
            rms_db = 20.0 * np.log10(rms) if rms > 1e-9 else -np.inf

            self._recent.append((flux, frame_time, rms_db))
            self._flux_history.append(flux)

            onset = self._maybe_emit_onset()
            if onset is not None:
                onsets.append(onset)

            self._next_frame_offset += p.hop_size

        # Trim consumed prefix so the buffer doesn't grow unbounded.
        if self._next_frame_offset > p.frame_size:
            drop = self._next_frame_offset - p.frame_size
            self._buffer = self._buffer[drop:]
            self._buffer_start_time += drop / p.samplerate
            self._next_frame_offset -= drop

        return onsets

    def _maybe_emit_onset(self) -> Onset | None:
        """Look at the middle of the last three frames and decide if it's a peak."""
        p = self.params
        if len(self._recent) < 3 or len(self._flux_history) < 3:
            return None

        f0, _, _ = self._recent[0]
        f1, t1, db1 = self._recent[1]
        f2, _, _ = self._recent[2]

        if db1 < p.noise_floor_db:
            return None

        # Adaptive threshold: local mean of recent flux, excluding the peak itself.
        history = list(self._flux_history)[:-1]
        if not history:
            return None
        local_mean = float(np.mean(history))
        if local_mean <= 0.0:
            local_mean = 1e-6

        if f1 <= f0 or f1 < f2:
            return None
        if f1 < local_mean * p.threshold_factor:
            return None

        # Parabolic interpolation around the peak frame for sub-hop timing.
        # Offset in fractional hops, clamped to +/- 0.5 to stay between neighbours.
        denom = f0 - 2.0 * f1 + f2
        if denom < 0:
            offset_hops = 0.5 * (f0 - f2) / denom
            offset_hops = max(-0.5, min(0.5, offset_hops))
        else:
            offset_hops = 0.0
        peak_time = t1 + offset_hops * (p.hop_size / p.samplerate)

        if (peak_time - self._last_onset_time) * 1000.0 < p.min_interval_ms:
            return None
        self._last_onset_time = peak_time

        return Onset(time_s=peak_time, strength=f1, rms_dbfs=db1)


def detect_onsets(blocks: Iterable[AudioBlock],
                  params: DetectorParams | None = None) -> List[Onset]:
    """Convenience helper: run the detector over a finite stream of blocks."""
    det = OnsetDetector(params)
    out: List[Onset] = []
    for b in blocks:
        out.extend(det.process(b))
    return out
