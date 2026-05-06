"""Standalone VU meter for verifying mic capture.

Run with::

    python -m beatcheck.mic_check

Reads settings from ``config.json``; CLI flags override for this run.
Use ``--save`` to persist any overrides back to the config file.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from .audio import AudioConfig, AudioInput, default_input_device, list_input_devices
from .config import DEFAULT_CONFIG_PATH, load_config, save_config


BAR_WIDTH = 50
REFRESH_HZ = 30


def _rms_dbfs(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -math.inf
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms <= 1e-9:
        return -math.inf
    return 20.0 * math.log10(rms)


def _format_bar(db: float, peak_db: float, floor_db: float = -60.0) -> str:
    def _frac(value: float) -> float:
        if value == -math.inf:
            return 0.0
        return max(0.0, min(1.0, (value - floor_db) / (-floor_db)))

    level = int(_frac(db) * BAR_WIDTH)
    peak = int(_frac(peak_db) * BAR_WIDTH)
    cells = []
    for i in range(BAR_WIDTH):
        if i < level:
            cells.append("#")
        elif i == peak:
            cells.append("|")
        else:
            cells.append("-")
    return "".join(cells)


def _print_devices() -> None:
    print("Input devices:")
    for d in list_input_devices():
        print(f"  [{d['index']:>2}] {d['name']} ({d['max_input_channels']} ch)")
    default = default_input_device()
    if default is not None:
        print(f"\nDefault input: [{default['index']}] {default['name']}")


def _coerce_device(value: str | None) -> int | str | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mic level meter")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH),
                        help="Path to config file (default: config.json)")
    parser.add_argument("--device", default=None,
                        help="Override input device (index or name substring)")
    parser.add_argument("--samplerate", type=int, default=None)
    parser.add_argument("--blocksize", type=int, default=None)
    parser.add_argument("--list", action="store_true",
                        help="List input devices and exit")
    parser.add_argument("--save", action="store_true",
                        help="Save the effective settings back to the config file")
    args = parser.parse_args(argv)

    if args.list:
        _print_devices()
        return 0

    config_path = Path(args.config)
    cfg = load_config(config_path)

    if args.device is not None:
        cfg.audio.device = _coerce_device(args.device)
    if args.samplerate is not None:
        cfg.audio.samplerate = args.samplerate
    if args.blocksize is not None:
        cfg.audio.blocksize = args.blocksize

    if args.save:
        path = save_config(cfg, config_path)
        print(f"Saved config to {path}")

    audio_config = AudioConfig(
        samplerate=cfg.audio.samplerate,
        blocksize=cfg.audio.blocksize,
        channels=1,
        device=cfg.audio.device,
    )

    device_label = cfg.audio.device if cfg.audio.device is not None else "default"
    print(f"Capturing: {audio_config.samplerate} Hz, "
          f"blocksize {audio_config.blocksize}, device {device_label}")
    print("Tap the pad or play a drum. Ctrl+C to quit.\n")

    peak_db = -math.inf
    peak_hold_until = 0.0
    refresh_period = 1.0 / REFRESH_HZ
    last_print = 0.0

    try:
        with AudioInput(audio_config) as mic:
            while True:
                block = mic.get_block(timeout=1.0)
                if block is None:
                    continue

                db = _rms_dbfs(block.samples)
                now = time.monotonic()
                if db > peak_db or now > peak_hold_until:
                    peak_db = db
                    peak_hold_until = now + 1.0

                if now - last_print >= refresh_period:
                    bar = _format_bar(db, peak_db)
                    db_str = f"{db:6.1f}" if db != -math.inf else "  -inf"
                    sys.stdout.write(f"\r[{bar}] {db_str} dBFS  drops:{mic.dropped_blocks} ")
                    sys.stdout.flush()
                    last_print = now
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
