"""Offline tests for analyze.ReferenceGrid, AdaptiveGrid, and FreeAnalyzer."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from beatcheck.analyze import AdaptiveGrid, FreeAnalyzer, ReferenceGrid


def assert_close(label: str, got: float, expected: float, tol: float = 1e-6) -> bool:
    ok = abs(got - expected) <= tol
    status = "OK" if ok else "FAIL"
    print(f"  [{status}] {label}: got {got:+.4f}, expected {expected:+.4f}")
    return ok


def main() -> int:
    print("ReferenceGrid tests\n")
    all_ok = True

    # Case 1: perfectly on grid -> all deviations zero (after the anchor).
    print("Case 1: perfectly on the grid (120 BPM, period 500 ms)")
    grid = ReferenceGrid(120.0)
    onsets = [0.137 + i * 0.500 for i in range(5)]
    devs = [grid.process(t).deviation_ms for t in onsets]
    for i, d in enumerate(devs[1:], start=1):
        all_ok &= assert_close(f"hit {i}", d, 0.0, tol=1e-6)

    # Case 2: every hit 12 ms late -> deviation +12 ms.
    print("\nCase 2: 12 ms late on every hit")
    grid = ReferenceGrid(120.0)
    grid.process(0.000)
    devs = []
    for i in range(1, 6):
        devs.append(grid.process(i * 0.500 + 0.012).deviation_ms)
    for i, d in enumerate(devs, start=1):
        all_ok &= assert_close(f"hit {i}", d, 12.0, tol=1e-3)

    # Case 3: rushing - every hit 8 ms early -> deviation -8 ms.
    print("\nCase 3: 8 ms early on every hit")
    grid = ReferenceGrid(100.0)  # period 600 ms
    grid.process(0.000)
    devs = []
    for i in range(1, 5):
        devs.append(grid.process(i * 0.600 - 0.008).deviation_ms)
    for i, d in enumerate(devs, start=1):
        all_ok &= assert_close(f"hit {i}", d, -8.0, tol=1e-3)

    # Case 4: missed beat (skip one) -> grid still finds nearest point.
    print("\nCase 4: skipped beat at hit #3")
    grid = ReferenceGrid(120.0)  # period 500 ms
    grid.process(0.000)
    grid.process(0.500)
    # Skip 1.000, jump to 1.500 (still on the grid).
    e = grid.process(1.500)
    all_ok &= assert_close("hit at 1.500s", e.deviation_ms or 0.0, 0.0, tol=1e-3)

    # ----- AdaptiveGrid tests ------------------------------------------------

    print("\nAdaptiveGrid tests")

    # Case A1: perfectly steady at the target BPM -> ~0 deviation everywhere,
    # current_bpm matches target.
    print("\nCase A1: steady at target (100 BPM, period 600 ms)")
    grid = AdaptiveGrid(100.0)
    onsets = [0.137 + i * 0.600 for i in range(20)]
    devs = [grid.process(t).deviation_ms for t in onsets]
    for i, d in enumerate(devs):
        all_ok &= assert_close(f"hit {i}", d or 0.0, 0.0, tol=1e-6)
    bpm = grid.current_bpm or 0.0
    all_ok &= assert_close("current_bpm at steady target", bpm, 100.0, tol=1e-3)

    # Case A2: steady but mistuned (target 100, actual 99.86 BPM).
    # Strict ReferenceGrid would show a linear ramp; AdaptiveGrid should
    # flatten it because the fit's slope tracks the source's actual period.
    print("\nCase A2: steady mistuned source (target 100, actual 99.86 BPM)")
    grid = AdaptiveGrid(100.0)
    actual_period = 60.0 / 99.86
    onsets = [i * actual_period for i in range(30)]
    devs = [grid.process(t).deviation_ms for t in onsets]
    # Once warmed up (window is 16 by default), residuals should be tiny.
    tail = [d or 0.0 for d in devs[-10:]]
    max_residual_ms = max(abs(d) for d in tail)
    if max_residual_ms < 0.5:
        print(f"  [OK] tail residuals < 0.5 ms (max {max_residual_ms:.4f} ms)")
    else:
        all_ok = False
        print(f"  [FAIL] tail residuals up to {max_residual_ms:.4f} ms")
    bpm = grid.current_bpm or 0.0
    all_ok &= assert_close("current_bpm tracks actual tempo", bpm, 99.86, tol=1e-2)

    # Case A3: one bad hit in an otherwise steady stream should produce a
    # visible residual at that hit, while neighbours stay near 0.
    print("\nCase A3: one late hit (+25 ms) in steady 100 BPM stream")
    grid = AdaptiveGrid(100.0, window=16)
    onsets = [i * 0.600 for i in range(20)]
    onsets[10] += 0.025  # 25 ms late
    devs = [grid.process(t).deviation_ms for t in onsets]
    bad = devs[10] or 0.0
    if bad > 15.0:
        print(f"  [OK] bad hit residual is +{bad:.2f} ms (>15 ms)")
    else:
        all_ok = False
        print(f"  [FAIL] bad hit residual only {bad:+.2f} ms; expected >+15")
    # Hits well away from the bad one should be near-zero.
    far = devs[-1] or 0.0
    all_ok &= assert_close("late residual after bad hit washes out",
                           far, 0.0, tol=2.0)

    # Case A4: invalid construction.
    print("\nCase A4: invalid args raise")
    try:
        AdaptiveGrid(0.0)
    except ValueError:
        print("  [OK] target_bpm <= 0 rejected")
    else:
        all_ok = False
        print("  [FAIL] target_bpm <= 0 was accepted")
    try:
        AdaptiveGrid(100.0, window=2)
    except ValueError:
        print("  [OK] window < 4 rejected")
    else:
        all_ok = False
        print("  [FAIL] window < 4 was accepted")

    # ----- FreeAnalyzer tests ------------------------------------------------

    print("\nFreeAnalyzer tests")

    # Case 5: perfectly steady - all deviations should be ~0 once warmed up.
    print("\nCase 5: steady 100 BPM (period 600 ms)")
    free = FreeAnalyzer(window=4)
    onsets = [i * 0.600 for i in range(8)]
    devs = [free.process(t).deviation_ms for t in onsets]
    # First (None) and second (None - no reference yet) entries are not deviations.
    all_ok &= devs[0] is None
    all_ok &= devs[1] is None
    print(f"  [{'OK' if devs[0] is None and devs[1] is None else 'FAIL'}] "
          f"first two events have None deviation")
    for i, d in enumerate(devs[2:], start=2):
        all_ok &= assert_close(f"hit {i}", d or 0.0, 0.0, tol=1e-6)
    bpm = free.current_bpm or 0.0
    all_ok &= assert_close("current_bpm after steady run", bpm, 100.0, tol=1e-3)

    # Case 6: gradual speed-up -> later IOIs shorter than rolling reference -> negative deviations.
    print("\nCase 6: speeding up (each IOI 5 ms shorter than the last)")
    free = FreeAnalyzer(window=4)
    iois = [0.500 - i * 0.005 for i in range(8)]
    t = 0.0
    free.process(t)
    devs = []
    for ioi in iois[1:]:
        t += ioi
        devs.append(free.process(t).deviation_ms)
    for i, d in enumerate(devs[2:], start=3):
        if d is None:
            all_ok = False
            print(f"  [FAIL] hit {i}: deviation is None")
        elif d >= 0:
            all_ok = False
            print(f"  [FAIL] hit {i}: expected negative deviation, got {d:+.2f}")
        else:
            print(f"  [OK] hit {i}: deviation {d:+.2f} ms (negative as expected)")

    print("\n" + ("ALL OK" if all_ok else "FAILURES"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
