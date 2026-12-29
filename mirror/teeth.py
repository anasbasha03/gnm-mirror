"""Are the teeth together? Seen in the picture, not guessed from the jaw.

Two or three millimetres of jaw decide whether a smile shows one closed row or a black slit. Landmarks on the chin are not that
exact, but the picture is plain: between closed teeth there is nothing dark, and below them no red tongue or lip.
"""
from __future__ import annotations

import cv2
import numpy as np

UPPER = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308)         # inner edge of the lips in the face mesh, corner to corner
LOWER = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308)
ROWS, COLUMNS = 24, 28
V = np.linspace(-0.25, 1.25, ROWS)                                  # 0 upper lip edge ... 1 lower; outside that the lips themselves
LUMA = np.float32([0.114, 0.587, 0.299])


def ramp(x, a: float, b: float) -> float:
    """0 at `a`, 1 at `b`."""
    x = float(np.clip((x - a) / (b - a), 0, 1))
    return x * x * (3 - 2 * x)


class Teeth:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.together = 0.0                                         # 1 = the picture shows closed teeth

    def measure(self, bgr: np.ndarray, mesh: np.ndarray, dt: float, calm: float = 1.0) -> float:
        seen = self.look(bgr, mesh)
        self.together += (seen - self.together) * (1 - float(np.exp(-dt / 0.10))) * max(calm, 0.1)
        return self.together

    @staticmethod
    def look(bgr: np.ndarray, mesh: np.ndarray) -> float:
        s, at = np.linspace(0.22, 0.78, COLUMNS), np.linspace(0, 1, len(UPPER))
        up, low = (np.stack([np.interp(s, at, mesh[list(ids), k]) for k in (0, 1)], 1) for ids in (UPPER, LOWER))
        scale = max(float(np.linalg.norm(mesh[263] - mesh[33])), 1.0) / 88.0            # pixels per millimetre: outer corners of the eyes
        apart = float(np.linalg.norm(low - up, axis=1).mean())
        if apart < 3 * scale or apart < 4:
            return 0.0
        p = up[None] + (low - up)[None] * V[:, None, None]
        lo = np.maximum(np.floor(p.min((0, 1))).astype(int) - 3, 0)
        hi = np.minimum(np.ceil(p.max((0, 1))).astype(int) + 4, bgr.shape[1::-1])
        if (hi - lo < 8).any():
            return 0.0
        part = cv2.GaussianBlur(bgr[lo[1]:hi[1], lo[0]:hi[0]], (0, 0), 0.8)
        q = (p - lo).astype(np.float32)
        x = cv2.remap(part, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        light = (x @ LUMA / 255) ** 2.2
        red = (x[..., 2] - x[..., 1]) / np.maximum(x.sum(2), 1)
        inside, lips = (V > 0.06) & (V < 0.94), (V < -0.08) | (V > 1.08)
        lip = max(min(float(np.median(light[V < -0.08])), float(np.median(light[V > 1.08]))), 1e-4)
        tooth = float(np.percentile(light[inside], 85))
        dark = light[inside] < min(0.4 * tooth, 0.55 * lip)
        slit = float(np.median(dark.sum(0))) * (V[1] - V[0]) * apart / scale            # millimetres
        redness = float(np.median(red[(V > 0.5) & (V < 0.95)])) / max(float(np.median(red[lips])), 0.02)
        return (ramp(tooth / lip, 1.3, 2.2) * (1 - ramp(slit, 1.0, 2.6)) * (1 - ramp(redness, 0.62, 0.86))
                * ramp(apart / scale, 3, 5) * (1 - ramp(apart / scale, 15, 18)))
