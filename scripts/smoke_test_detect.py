"""Synthetic test for the onset detector.

Generates a click track with known onset times, feeds it through the
streaming detector in chunks, and reports detection accuracy and timing
error. This lets us validate the algorithm without running the mic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Allow running from project root without installing.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from beatcheck.audio import AudioBlock
from beatcheck.detect import DetectorParams, OnsetDetector


SAMPLERATE = 44_100
BLOCKSIZE = 512


def make_click_track(bpm: float, n_clicks: int, samplerate: int = SAMPLERATE,
                     noise_db: float = -60.0) -> tuple[np.ndarray, list[float]]:
    """Return ``(samples, onset_times_s)`` for a synthetic click track."""
    period = 60.0 / bpm
    duration = period * (n_clicks + 1)
    n = int(duration * samplerate)
    rng = np.random.default_rng(0)
    noise_amp = 10 ** (noise_db / 20.0)
    samples = (rng.standard_normal(n).astype(np.float32) * noise_amp)

    # Each click: a 5 ms exponentially decaying burst of band-limited noise.
    click_len = int(0.005 * samplerate)
    decay = np.exp(-np.linspace(0, 6, click_len)).astype(np.float32)
    onset_times: list[float] = []
    for i in range(n_clicks):
        t = period * (i + 0.5)  # offset so first click isn't at sample 0
        onset_times.append(t)
        idx = int(t * samplerate)
        click = (rng.standard_normal(click_len).astype(np.float32) * decay) * 0.5
        end = min(idx + click_len, n)
        samples[idx:end] += click[: end - idx]

    return samples, onset_times


def feed_in_blocks(samples: np.ndarray, detector: OnsetDetector,
                   blocksize: int = BLOCKSIZE, samplerate: int = SAMPLERATE):
    detected = []
    n = len(samples)
    cursor = 0
    while cursor < n:
        end = min(cursor + blocksize, n)
        chunk = samples[cursor:end]
        block = AudioBlock(samples=chunk.astype(np.float32, copy=False),
                           time_s=cursor / samplerate)
        detected.extend(detector.process(block))
        cursor = end
    return detected


def match(detected_times: list[float], expected_times: list[float],
          tolerance_ms: float = 30.0) -> tuple[list[tuple[float, float, float]],
                                               list[float], list[float]]:
    """Pair each expected onset with the nearest detected onset within tolerance."""
    pairs: list[tuple[float, float, float]] = []
    used: set[int] = set()
    misses: list[float] = []
    tol = tolerance_ms / 1000.0
    for et in expected_times:
        best_i = -1
        best_err = float("inf")
        for i, dt in enumerate(detected_times):
            if i in used:
                continue
            err = abs(dt - et)
            if err < best_err:
                best_err = err
                best_i = i
        if best_i >= 0 and best_err <= tol:
            used.add(best_i)
            pairs.append((et, detected_times[best_i],
                          (detected_times[best_i] - et) * 1000.0))
        else:
            misses.append(et)
    extras = [t for i, t in enumerate(detected_times) if i not in used]
    return pairs, misses, extras


def run_case(name: str, bpm: float, n: int) -> bool:
    samples, expected = make_click_track(bpm, n)
    detector = OnsetDetector(DetectorParams(samplerate=SAMPLERATE))
    detected = feed_in_blocks(samples, detector)
    detected_times = [o.time_s for o in detected]
    pairs, misses, extras = match(detected_times, expected)

    if pairs:
        errs = [p[2] for p in pairs]
        ioi_errs = []
        for i in range(1, len(pairs)):
            measured_ioi = (pairs[i][1] - pairs[i - 1][1]) * 1000.0
            true_ioi = (pairs[i][0] - pairs[i - 1][0]) * 1000.0
            ioi_errs.append(measured_ioi - true_ioi)
        ioi_std = float(np.std(ioi_errs)) if ioi_errs else 0.0
    else:
        ioi_std = float("nan")

    ok = len(pairs) == n and not extras
    status = "OK" if ok else "FAIL"
    print(f"[{status}] {name:35}  matched {len(pairs):>3}/{n:<3}  "
          f"miss={len(misses):<2}  extra={len(extras):<2}  ioi_std={ioi_std:.2f}ms")
    return ok


def run_double_hits_case() -> bool:
    """Two hits 30 ms apart -> refractory should suppress the second."""
    samples, expected = make_click_track(120.0, 1)
    first_t = expected[0]
    rng = np.random.default_rng(1)
    click_len = int(0.005 * SAMPLERATE)
    decay = np.exp(-np.linspace(0, 6, click_len)).astype(np.float32)
    second_at = int((first_t + 0.030) * SAMPLERATE)
    samples[second_at:second_at + click_len] += (
        rng.standard_normal(click_len).astype(np.float32) * decay * 0.5
    )
    detector = OnsetDetector(DetectorParams(samplerate=SAMPLERATE,
                                            min_interval_ms=50.0))
    detected = feed_in_blocks(samples, detector)
    ok = len(detected) == 1
    status = "OK" if ok else "FAIL"
    print(f"[{status}] double-hit 30ms apart, min_interval=50ms  "
          f"detected {len(detected)} (expected 1)")
    return ok


def main() -> int:
    print("Onset detector smoke tests\n")
    cases = [
        ("steady 120 BPM, 10 hits", 120.0, 10),
        ("steady 60 BPM, 6 hits",   60.0, 6),
        ("fast 200 BPM, 20 hits",   200.0, 20),
        ("slow 40 BPM, 5 hits",     40.0, 5),
    ]
    results = [run_case(name, bpm, n) for name, bpm, n in cases]
    results.append(run_double_hits_case())
    failed = sum(1 for r in results if not r)
    print(f"\n{len(results) - failed}/{len(results)} cases passed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
