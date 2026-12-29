"""How the hologram looks: colours, brightness, size. Chosen in the settings (mirror/settings.py), kept in look.json beside the program.

Without look.json, or with every value at its default, the picture is the original one.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .paths import ROOT

PATH = ROOT / "look.json"
SLOTS = 3                    # looks of one's own that can be kept


@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    default: str | float     # "#rrggbb" or a number
    low: float = 0.0
    high: float = 2.0
    unit: str = "%"          # how the number is shown; the value itself is a factor

    @property
    def is_colour(self) -> bool:
        return isinstance(self.default, str)

    def clean(self, value) -> str | float:
        """The value if it makes sense, brought into range; otherwise the default."""
        if self.is_colour:
            return as_hex(value) or self.default
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            return self.default
        return round(float(np.clip(value, self.low, self.high)), 3)


PAGES: dict[str, tuple[Setting, ...]] = {
    "Particles": (
        Setting("cool", "Color 1", "#13bcff"),
        Setting("warm", "Color 2", "#e36eff"),
        Setting("highlight", "Highlights", "#dbf8ff"),
        Setting("size", "Particle size", 1.0, 0.7, 2.5),
        Setting("amount", "Number of particles", 1.0, 0.15, 1.0),
        Setting("glow", "Glow", 1.0, 0.0, 3.0),
        Setting("dust", "Floating dust", 1.0, 0.0, 3.0),
        Setting("drift", "Speed of the color movement", 1.0, 0.0, 4.0),
    ),
    "Face": (
        Setting("face", "Face brightness", 1.0, 0.2, 3.0),
        Setting("outline", "Glowing outline", 1.0, 0.0, 3.0),
        Setting("detail", "Brows, beard and skin marks", 1.0, 0.0, 1.8),
        Setting("teeth", "Teeth brightness", 1.0, 0.0, 2.5),
        Setting("shoulders", "Neck and shoulders", 1.0, 0.0, 3.0),
        Setting("scale", "Avatar size", 1.0, 0.6, 1.5),
        Setting("height", "Avatar height", 0.0, -0.3, 0.3, "+%"),
    ),
    "Eyes": (
        Setting("iris", "Iris color", "#11c5ff"),
        Setting("pupil", "Pupil color", "#000000"),
        Setting("iris_light", "Iris brightness", 1.0, 0.0, 3.0),
        Setting("whites", "White of the eye", 1.0, 0.0, 2.5),
        Setting("pupil_size", "Pupil size", 1.0, 0.5, 1.6),
    ),
    "Background": (
        Setting("background", "Background color", "#03040a"),
        Setting("halo", "Light behind the head", "#2a4bff"),
        Setting("halo_light", "Strength of the light", 0.0, 0.0, 1.0),
        Setting("exposure", "Brightness of the whole picture", 1.0, 0.3, 2.5),
    ),
}
SETTINGS: dict[str, Setting] = {s.key: s for page in PAGES.values() for s in page}
COLOURS = tuple(k for k, s in SETTINGS.items() if s.is_colour)

# Ready-made colours. They leave sizes and brightness as they are.
THEMES: dict[str, dict[str, str]] = {
    "Original": {},
    "Ice": dict(cool="#9fe4ff", warm="#4a8dff", highlight="#ffffff", iris="#c4f1ff", halo="#2f7dff"),
    "Emerald": dict(cool="#3dffb4", warm="#12c46a", highlight="#e2fff0", iris="#8dffd2", halo="#0a8f55"),
    "Gold": dict(cool="#ffcf6b", warm="#ff8c1a", highlight="#fff3d6", iris="#ffe08a", halo="#b35a00"),
    "Ruby": dict(cool="#ff6a5a", warm="#e3123f", highlight="#ffe0dc", iris="#ff9d8f", halo="#8f0d25"),
    "Silver": dict(cool="#dfe8f2", warm="#8e9db3", highlight="#ffffff", iris="#ffffff", halo="#6d7f99"),
    "Neon": dict(cool="#19ffd9", warm="#ff2bd1", highlight="#f4fff9", iris="#fff04a", halo="#5a1bff"),
    "Sunset": dict(cool="#ffa23d", warm="#ff3d86", highlight="#ffe9cf", iris="#ffd28a", halo="#a3195b"),
}


def as_hex(text) -> str | None:
    """"#rrggbb" from what somebody typed or pasted: with or without #, also the short form with three digits."""
    if not isinstance(text, str):
        return None
    t = text.strip().lstrip("#").lower()
    if len(t) == 3:
        t = "".join(c * 2 for c in t)
    return "#" + t if len(t) == 6 and all(c in "0123456789abcdef" for c in t) else None


def rgb(colour: str) -> tuple[int, int, int]:
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def linear(colour: str) -> np.ndarray:
    c = np.array(rgb(colour)) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def theme(name: str) -> dict[str, str]:
    """All colours of a theme."""
    return {k: THEMES[name].get(k, SETTINGS[k].default) for k in COLOURS}


# The original palette, linear light. The two colours that can be chosen each bring a deeper relative, the first one also a lighter one.
BLUE, AZURE, CYAN = (0.0176, 0.1221, 1.0), (0.0060, 0.5000, 1.0), (0.0, 0.7305, 1.0)
VIOLET, ORCHID, PALE = (0.3005, 0.0865, 1.0), (0.7835, 0.1559, 1.0), (0.7011, 0.9387, 1.0)
BACK = (0.000762, 0.001137, 0.003033)


def relative(colour: np.ndarray, power: float, home, home_relative) -> np.ndarray:
    """A purer (power > 1) or paler colour of the same kind. Near the original colour it glides into the original relative."""
    bend = lambda c: c.max() * (c / max(c.max(), 1e-6)) ** power
    home = np.array(home)
    near = max(0.0, 1 - float(np.linalg.norm(colour - home)) / 0.35) ** 2
    return np.clip(bend(colour) + (np.array(home_relative) - bend(home)) * near, 0, None)


class Look:
    def __init__(self, values: dict | None = None) -> None:
        values = values if isinstance(values, dict) else {}
        self.values = {k: s.clean(values.get(k, s.default)) for k, s in SETTINGS.items()}

    def __getitem__(self, key: str):
        return self.values[key]

    def __eq__(self, other) -> bool:
        return isinstance(other, Look) and self.values == other.values

    def change(self, **values) -> "Look":
        return Look(self.values | values)

    def light(self, key: str, original) -> np.ndarray:
        """A colour as linear light; the default is the exact original, not its rounded #rrggbb."""
        return np.array(original) if self[key] == SETTINGS[key].default else linear(self[key])

    def uniforms(self) -> dict[str, tuple | float]:
        """What the shaders need (names as in core.glsl, particle.glsl, final.frag)."""
        v = self.values
        cool, warm = self.light("cool", AZURE), self.light("warm", ORCHID)
        iris = self.light("iris", np.array(AZURE) * 0.75 + np.array(CYAN) * 0.25)
        colours = dict(uAzure=cool, uBlue=relative(cool, 3.0, AZURE, BLUE), uCyan=relative(cool, 0.45, AZURE, CYAN),
                       uOrchid=warm, uViolet=relative(warm, 3.0, ORCHID, VIOLET), uPale=self.light("highlight", PALE),
                       uIris=iris, uPupil=linear(v["pupil"]), uBack=self.light("background", BACK), uHalo=linear(v["halo"]) * v["halo_light"])
        return {k: tuple(float(x) for x in c) for k, c in colours.items()} | dict(
            uFace=(v["face"], v["outline"], v["detail"], v["shoulders"]),
            uEyes=(v["iris_light"], v["whites"], 0.46 * v["pupil_size"], v["teeth"]),
            uShare=self.share, uGrain=(v["size"], v["scale"], v["dust"], self.share ** -0.85))

    @property
    def share(self) -> float:
        """Share of the skin particles that is drawn. Large ones need fewer; all of them would take the time the tracking needs."""
        return float(self["amount"] * min(1.0, self["size"] ** -1.2))


class Store:
    """The look in use and the kept ones, in one small text file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or os.environ.get("GNM_MIRROR_LOOK") or PATH)
        self.look, self.kept = Look(), [None] * SLOTS
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.look = Look(data.get("look"))
            kept = data.get("kept")
            self.kept = [Look(k) if isinstance(k, dict) else None for k in (kept if isinstance(kept, list) else [])[:SLOTS]]
            self.kept += [None] * (SLOTS - len(self.kept))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError) as exc:    # a damaged file must not keep the hologram from starting
            print(f"{self.path.name} cannot be read, the original look is used: {exc}", flush=True)

    def save(self) -> str:
        """Empty when it worked, else the reason."""
        data = dict(look=self.look.values, kept=[k.values if k else None for k in self.kept])
        part = self.path.with_suffix(".part")
        try:
            part.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(part, self.path)
            return ""
        except OSError as exc:
            print(f"{self.path.name} could not be saved: {exc}", flush=True)
            return exc.strerror or "unknown reason"
