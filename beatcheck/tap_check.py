"""Interactive onset-detection tester.

Run with::

    python -m beatcheck.tap_check

Listens to the configured mic and prints a line every time it detects a
hit. Each line shows the inter-onset interval (ms), instantaneous BPM,
RMS level, and a small bar showing the hit's strength relative to the
recent rolling average. Use this to tune detection settings in
``config.json`` for your room and pad.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .audio import AudioConfig, AudioInput
from .config import DEFAULT_CONFIG_PATH, load_config, save_config
from .detect import DetectorParams, OnsetDetector


STRENGTH_BAR_WIDTH = 20


def _strength_bar(strength: float, reference: float) -> str:
    if reference <= 0:
        frac = 0.0
    else:
        frac = min(1.0, strength / (reference * 6.0))
    filled = int(frac * STRENGTH_BAR_WIDTH)
    return "#" * filled + "-" * (STRENGTH_BAR_WIDTH - filled)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Onset detection tester")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--threshold-factor", type=float, default=None,
                        help="Override detection.threshold_factor for this run")
    parser.add_argument("--noise-floor-db", type=float, default=None,
                        help="Override detection.noise_floor_db for this run")
    parser.add_argument("--min-interval-ms", type=float, default=None,
                        help="Override detection.min_interval_ms for this run")
    parser.add_argument("--save", action="store_true",
                        help="Save effective detection settings back to config")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    cfg = load_config(config_path)

    if args.threshold_factor is not None:
        cfg.detection.threshold_factor = args.threshold_factor
    if args.noise_floor_db is not None:
        cfg.detection.noise_floor_db = args.noise_floor_db
    if args.min_interval_ms is not None:
        cfg.detection.min_interval_ms = args.min_interval_ms

    if args.save:
        save_config(cfg, config_path)
        print(f"Saved config to {config_path}")

    audio_config = AudioConfig(
        samplerate=cfg.audio.samplerate,
        blocksize=cfg.audio.blocksize,
        channels=1,
        device=cfg.audio.device,
    )
    detector_params = DetectorParams(
        samplerate=cfg.audio.samplerate,
        noise_floor_db=cfg.detection.noise_floor_db,
        threshold_factor=cfg.detection.threshold_factor,
        min_interval_ms=cfg.detection.min_interval_ms,
    )

    print(f"Listening on {cfg.audio.device or 'default device'} "
          f"@ {audio_config.samplerate} Hz")
    print(f"Noise floor: {detector_params.noise_floor_db:.1f} dBFS  |  "
          f"threshold x{detector_params.threshold_factor:.2f}  |  "
          f"min interval {detector_params.min_interval_ms:.0f} ms")
    print("Tap your pad. Ctrl+C to quit.\n")
    print(f"{'#':>4}  {'time(s)':>8}  {'IOI(ms)':>8}  {'BPM':>6}  {'dBFS':>6}  strength")
    print("-" * 70)

    last_time: float | None = None
    rolling_strength = 1e-3
    count = 0

    try:
        with AudioInput(audio_config) as mic:
            detector = OnsetDetector(detector_params)
            while True:
                block = mic.get_block(timeout=1.0)
                if block is None:
                    continue
                for onset in detector.process(block):
                    count += 1
                    rolling_strength = 0.9 * rolling_strength + 0.1 * onset.strength
                    if last_time is None:
                        ioi_ms = 0.0
                        bpm = 0.0
                    else:
                        ioi = onset.time_s - last_time
                        ioi_ms = ioi * 1000.0
                        bpm = 60.0 / ioi if ioi > 0 else 0.0
                    last_time = onset.time_s

                    db = onset.rms_dbfs if onset.rms_dbfs != float("-inf") else -99.0
                    bar = _strength_bar(onset.strength, rolling_strength)
                    print(f"{count:>4}  {onset.time_s:>8.3f}  {ioi_ms:>8.1f}  "
                          f"{bpm:>6.1f}  {db:>6.1f}  {bar}")
    except KeyboardInterrupt:
        print(f"\nStopped. Detected {count} hits.")
        return 0
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
