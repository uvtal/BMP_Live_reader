# Drumming — live beat detection & consistency tracker

A minimal Windows desktop app that listens to a drum (or practice pad) via
microphone, detects each hit in real time, and shows how consistent your
timing is.

## Status

Built incrementally in milestones.

- [x] **M1** — audio capture + live mic level meter
- [x] **M2** — streaming spectral-flux onset detector (custom, percussion-tuned)
- [x] **M3** — PyQt6 GUI with Mode A + scrolling deviation graph + basic stats
- [x] **M5** — Mode B: rolling tempo inference, current-BPM readout, deviation bar
- [ ] **M4** — richer stats (histogram, rolling consistency curve)
- [ ] **M6** — session logging (CSV + JSON sidecar)
- [ ] **M7** — settings panel + polish

## Quick start

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

(If `Activate.ps1` errors out due to execution policy, just call
`.\.venv\Scripts\python.exe ...` directly — no need to activate.)

### Verify mic capture

```powershell
.\.venv\Scripts\python.exe -m beatcheck.mic_check
```

A live VU bar prints; tap your pad to see it jump. `Ctrl+C` to exit.

### Verify onset detection (console)

```powershell
.\.venv\Scripts\python.exe -m beatcheck.tap_check
```

Prints one line per detected hit, including inter-onset interval (ms),
instantaneous BPM, RMS level, and a strength bar.

### Run the GUI

```powershell
.\.venv\Scripts\python.exe -m beatcheck
```

Opens the main window. Two modes:

- **Reference BPM**: pick a target tempo. The grid's tempo is fitted
  continuously to your most recent hits via least-squares regression,
  so a steady rhythm at *any* tempo reads ~0 deviation; transient
  off-beats stick out as residual peaks. The big readout shows your
  *current* BPM, with the typed target as a sub-caption. The deviation
  bar shows EARLY/LATE relative to your local rhythm. Tendency
  appends "+/-X.X BPM vs target" if your steady tempo has settled
  away from the typed target.
- **Free / self-consistency**: no target. Tempo is inferred from a
  rolling median of your inter-onset intervals; the big readout shows
  your *current* BPM and the deviation bar shows whether each hit was
  FASTER or SLOWER than your rolling tempo.

In both modes the green band on the plot marks +/-30 ms. Click
**Stop** when done.

### Synthetic tests

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test_detect.py
```

Validates the detector against generated click tracks at multiple tempos
and a double-hit refractory case. All 5 cases should pass with
inter-onset-interval std-dev under ~1 ms.

## Configuration

All settings live in `config.json` at the project root. CLI flags
override for the current run; pass `--save` on either runner to persist
overrides.

```json
{
  "audio":     { "device": null, "samplerate": 44100, "blocksize": 512, "channels": 1 },
  "detection": { "noise_floor_db": -50.0, "threshold_factor": 2.2, "min_interval_ms": 50.0,
                 "method": "spectral_flux" },
  "reference": { "target_bpm": 100.0, "subdivision": 1, "audible_click": true }
}
```

- `audio.device` — `null` for system default, or an integer (see
  `python -m beatcheck.mic_check --list`) or a name substring.
- `detection.noise_floor_db` — frames quieter than this are ignored.
  Lower = more sensitive (catches quiet pad taps), higher = more
  rejection of room noise.
- `detection.threshold_factor` — onset peak must exceed this multiple of
  the recent local-mean spectral flux. Higher = stricter.
- `detection.min_interval_ms` — refractory window so a single hit can't
  trigger twice.

## Project layout

```
beatcheck/
  __main__.py    # python -m beatcheck -> launch GUI
  audio.py       # streaming mic capture (queue of fixed-size blocks)
  detect.py      # spectral-flux onset detector
  analyze.py     # AdaptiveGrid + ReferenceGrid + FreeAnalyzer + TimingEvent
  widgets.py     # custom Qt widgets (DeviationBar)
  worker.py      # QThread bridge: audio -> detector -> Qt signals
  ui.py          # PyQt6 main window
  config.py      # JSON-backed settings
  mic_check.py   # standalone VU meter (M1)
  tap_check.py   # standalone onset tester (M2)
scripts/
  smoke_test_detect.py
  smoke_test_grid.py
config.json
requirements.txt
```
