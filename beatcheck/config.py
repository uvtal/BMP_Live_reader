"""Application settings, persisted as JSON.

Single source of truth for everything the user can tweak. Loaded from
``config.json`` at the project root by default; CLI flags layered on top
override the file values for that run, and ``save_config`` writes back.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path("config.json")


@dataclass
class AudioSettings:
    device: int | str | None = None
    samplerate: int = 44_100
    blocksize: int = 512
    channels: int = 1


@dataclass
class DetectionSettings:
    """Onset detection knobs (spectral-flux detector)."""

    noise_floor_db: float = -50.0   # frames quieter than this are ignored
    threshold_factor: float = 2.2   # peak must exceed factor * local mean flux
    min_interval_ms: float = 50.0   # refractory window (no double-triggers)
    method: str = "spectral_flux"


@dataclass
class ReferenceSettings:
    """Mode A: target metronome (used from Milestone 3 onwards)."""

    target_bpm: float = 100.0
    subdivision: int = 1
    audible_click: bool = True


@dataclass
class Config:
    audio: AudioSettings = field(default_factory=AudioSettings)
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    reference: ReferenceSettings = field(default_factory=ReferenceSettings)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        cfg = cls()
        for f in fields(cls):
            section = data.get(f.name)
            if not isinstance(section, dict):
                continue
            current = getattr(cfg, f.name)
            for key, value in section.items():
                if hasattr(current, key):
                    setattr(current, key, value)
        return cfg


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Load config from ``path``; return defaults if the file is missing."""
    p = Path(path)
    if not p.exists():
        return Config()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[config] Could not read {p}: {exc}. Using defaults.")
        return Config()
    return Config.from_dict(data)


def save_config(config: Config, path: Path | str = DEFAULT_CONFIG_PATH) -> Path:
    p = Path(path)
    p.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    return p
