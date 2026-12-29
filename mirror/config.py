"""Settings: built-in defaults overlaid with config.toml."""
from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path

from .paths import ROOT

DEFAULTS: dict[str, dict] = {
    "camera": dict(device=0, width=1280, height=720, fps=30, backend="auto", mirror=True, fov_degrees=60.0),
    "tracker": dict(threads=2, answers_per_second=5.0, max_sigma=0.045, rotation_smooth_ms=45, expression_smooth_ms=25, language="en"),
    "calibration": dict(centre_degrees=10, side_degrees=20, interval_ms=300, min_face_fraction=0.16,
                        min_brightness=45, max_brightness=225, min_sharpness=14),
    "render": dict(width=1280, height=720, surface_particles=262144, free_particles=32768, max_fps=0,
                   bloom=0.55, exposure=1.0, likeness=1.0, audience_monitor=-1, operator_scale=1.0),
    "box": dict(rotate=0, wait_seconds=1.2, messages=True),
}


def load(path: Path | None = None) -> dict[str, dict]:
    path = path or Path(os.environ.get("GNM_MIRROR_CONFIG") or ROOT / "config.toml")
    cfg = copy.deepcopy(DEFAULTS)
    if path.exists():
        for section, values in tomllib.loads(path.read_text(encoding="utf-8")).items():
            if section not in cfg:
                raise ValueError(f"{path.name}: unknown section [{section}]")
            for key, value in values.items():
                if key not in cfg[section]:
                    raise ValueError(f"{path.name}: unknown setting {section}.{key}")
                cfg[section][key] = type(cfg[section][key])(value)
    return cfg
