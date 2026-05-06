"""Microphone capture.

Wraps ``sounddevice.InputStream`` so the rest of the app can subscribe to
fixed-size audio blocks without touching PortAudio directly. The capture
callback runs on a high-priority audio thread and must stay light, so it
only enqueues frames; consumers pull from the queue in their own thread.
"""

from __future__ import annotations

import queue
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
import sounddevice as sd


@dataclass(frozen=True)
class AudioConfig:
    samplerate: int = 44_100
    blocksize: int = 512
    channels: int = 1
    device: Optional[int | str] = None


@dataclass(frozen=True)
class AudioBlock:
    """A captured chunk of mono audio plus the stream time of its first sample."""

    samples: np.ndarray
    time_s: float


class AudioInput:
    """Streaming microphone capture with a thread-safe block queue."""

    def __init__(self, config: AudioConfig | None = None, queue_maxsize: int = 64) -> None:
        self.config = config or AudioConfig()
        self._queue: queue.Queue[AudioBlock] = queue.Queue(maxsize=queue_maxsize)
        self._stream: sd.InputStream | None = None
        self._dropped_blocks = 0

    def __enter__(self) -> "AudioInput":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self) -> None:
        if self._stream is not None:
            return
        self._stream = sd.InputStream(
            samplerate=self.config.samplerate,
            blocksize=self.config.blocksize,
            channels=self.config.channels,
            dtype="float32",
            device=self.config.device,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is None:
            return
        self._stream.stop()
        self._stream.close()
        self._stream = None

    def get_block(self, timeout: float | None = 1.0) -> AudioBlock | None:
        """Block for up to ``timeout`` seconds and return the next block, or None."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    @property
    def dropped_blocks(self) -> int:
        return self._dropped_blocks

    def _callback(self, indata, frames, time_info, status) -> None:  # type: ignore[no-untyped-def]
        if status:
            print(f"[audio] {status}", file=sys.stderr)
        # Collapse to mono float32 view.
        if indata.shape[1] > 1:
            mono = indata.mean(axis=1).astype(np.float32, copy=False)
        else:
            mono = indata[:, 0].astype(np.float32, copy=False)
        block = AudioBlock(samples=mono.copy(), time_s=time_info.inputBufferAdcTime)
        try:
            self._queue.put_nowait(block)
        except queue.Full:
            self._dropped_blocks += 1


def list_input_devices() -> list[dict]:
    """Return all input-capable devices."""
    return [d for d in sd.query_devices() if d["max_input_channels"] > 0]


def default_input_device() -> dict | None:
    try:
        idx = sd.default.device[0]
    except Exception:
        return None
    if idx is None or idx < 0:
        return None
    return sd.query_devices(idx)
