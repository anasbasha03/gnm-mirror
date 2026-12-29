"""What makes a face recognisable beyond its shape: brows, lashes, beard, lips, creases, hairline.

The scan pictures are read back through the fitted head. Room light is estimated from the head's own
surface directions and removed, so only the light and dark of the skin itself is left: one number per
particle, in stops. There is no colour in it. It lives in memory for one session, like the fitted head.

A hologram that copies every dark patch looks like a skull: hair becomes a black cap and shaded eye sockets become
holes. So hair is left out, broad dark areas are softened, and only the fine marks keep their full strength.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .bust import FEATURE, SKIN, Bust, bindings
from .fit import Camera, Fit
from .gnm import LEFT_EYE, NECK, NUM_VERTICES, RIGHT_EYE, Head
from .relief import EMPTY, MIDDLE, STEPS

RANGE = (-2.6, 1.0)         # stops
DEEPEST = 1.25              # stops; darker marks approach this and never pass it
BROAD = 0.50                # share kept of dark areas wider than about 2 cm, such as a beard
MARKS = 1.25                # fine marks such as brows, lashes and lip lines are drawn a little stronger than they are
SOCKET = 0.12               # the same around the eyes, where such areas are room shadow


def ramp(x: np.ndarray, start: float, end: float) -> np.ndarray:
    t = np.clip((x - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


@dataclass
class View:
    """One scan picture: only the part with the face, and where that part sits in the full picture."""
    gray: np.ndarray
    left: int
    top: int
    fit: Fit
    camera: Camera


def crop(bgr: np.ndarray, points: np.ndarray, fit: Fit, camera: Camera) -> View:
    lo, hi = points.min(0), points.max(0)
    pad = 0.25 * (hi - lo).max()
    h, w = bgr.shape[:2]
    x0, y0 = np.clip(lo - pad, 0, (w - 2, h - 2)).astype(int)
    x1, y1 = np.clip(hi + pad, (x0 + 2, y0 + 2), (w, h)).astype(int)
    return View(cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), int(x0), int(y0), fit, camera)


def harmonics(n: np.ndarray) -> np.ndarray:
    """Second-order light over direction: enough for any soft room light on a matte surface."""
    x, y, z = n.T
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], 1)


class Likeness:
    def __init__(self, bust: Bust, surface: int, free: int) -> None:
        self.bust, self.head = bust, bust.head
        bind = bindings(bust, surface, free)
        a, b = bind["a"].reshape(-1, 4)[:surface], bind["b"].reshape(-1, 4)[:surface]
        material = a[:, 3].astype(int)
        self.count = surface
        self.at = np.flatnonzero(((material == SKIN) | (material == FEATURE)) & (a[:, :3].max(1) < NUM_VERTICES))
        self.corners = a[self.at, :3].astype(np.int32)
        self.bary = np.column_stack([1 - b[self.at, 0] - b[self.at, 1], b[self.at, :2]]).astype(np.float32)
        t = self.head.triangles
        e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)
        self.i, self.j = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
        self.degree = np.maximum(np.bincount(self.i, minlength=NUM_VERTICES), 1)
        # Regions, on the rest head: they hold for everybody because the mesh is the same.
        v = self.blend(self.head.template)
        eyes = np.min([np.hypot(v[:, 0] - c[0], (v[:, 1] - c[1] + 0.003) * 1.25) for c in self.head.template_joints[[LEFT_EYE, RIGHT_EYE]]], axis=0)
        self.broad = BROAD + (SOCKET - BROAD) * ramp(eyes, 0.034, 0.020)
        # Hair: everything above the brows and behind the temples stays plain, glowing skin.
        self.face = ramp(v[:, 1], 0.343, 0.329) * ramp(v[:, 2], 0.052, 0.078)
        self.neck = ramp(self.blend(self.head.weights[:, NECK].astype(np.float32)), 0.25, 0.85)     # stays quiet, below the glowing face

    def blend(self, values: np.ndarray) -> np.ndarray:
        """Vertex values at the particles."""
        w = self.bary if values.ndim == 1 else self.bary[:, :, None]
        return (values[self.corners] * w).sum(1)

    def read(self, view: View, neutral: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Skin darkness in stops and how well this picture shows it, for every skin particle."""
        f = view.fit
        r = f.rotation.astype(np.float32)
        shape = self.head.express(neutral, f.expression)
        p = self.blend(shape @ r.T + f.translation.astype(np.float32))
        n = self.blend(self.head.normals(shape) @ r.T)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        facing = -np.einsum("ij,ij->i", n, p) / np.linalg.norm(p, axis=1)
        xy = view.camera.project(p).astype(np.float32) - np.float32([view.left, view.top])
        h, w = view.gray.shape
        inside = (xy[:, 0] > 1) & (xy[:, 1] > 1) & (xy[:, 0] < w - 2) & (xy[:, 1] < h - 2)
        # A coarse depth picture of the particles themselves: the nose may hide part of the cheek.
        cell = max(h, w) / 160
        key = (np.clip(xy[:, 1], 0, h - 1) // cell).astype(int) * 200 + (np.clip(xy[:, 0], 0, w - 1) // cell).astype(int)
        front = np.full(key.max() + 1, np.inf, np.float32)
        np.minimum.at(front, key, -p[:, 2])
        clear = -p[:, 2] - front[key] < 0.010
        weight = np.clip((facing - 0.15) / 0.55, 0, 1) ** 2 * inside * clear
        rows = -(-len(xy) // 1024)                          # OpenCV wants maps smaller than 32768 on a side
        grid = np.resize(xy, (rows * 1024, 2)).reshape(rows, 1024, 2)
        light = cv2.remap(view.gray, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1)[:len(xy)]
        stops = 2.2 * np.log2((light.astype(np.float32) + 5) / 260)
        some = np.flatnonzero(weight > 0.15)[::7]
        if len(some) < 200:
            return stops * 0, weight * 0
        basis = harmonics(n)
        a, y, k = basis[some], stops[some], weight[some]
        trust = np.ones(len(some), np.float32)
        for _ in range(8):                                  # hair and brows are far darker than skin: they must not count as shade
            m = a * (k * trust)[:, None]
            c = np.linalg.solve(m.T @ a + np.diag([1e-3] + [4.0] * 3 + [12.0] * 5) * len(some) / 1000, m.T @ y)
            e = y - a @ c
            trust = 1 / (1 + (e / np.where(e < 0, 0.30, 0.55)) ** 2)
        return stops - basis @ c, weight

    def spread(self, value: np.ndarray, known: np.ndarray, rounds: int = 90) -> np.ndarray:
        """Continue known vertex values over the parts the camera never saw, fading to plain skin."""
        v = value * known
        for _ in range(rounds):
            near = np.bincount(self.i, v[self.j], len(v)) / self.degree
            v = value * known + near * (1 - known) * 0.995
        return v

    def soften(self, value: np.ndarray, wide: np.ndarray) -> np.ndarray:
        """Keep the marks, calm the patches."""
        broad = wide
        for _ in range(24):
            broad = 0.5 * broad + 0.5 * np.bincount(self.i, broad[self.j], len(broad)) / self.degree
        broad = self.blend(broad.astype(np.float32))
        value = ((value - broad) * MARKS + broad * self.broad) * self.face
        value = np.where(value < 0, -DEEPEST * (1 - np.exp(value / DEEPEST)), np.minimum(value, 0.6))
        return value * (1 - self.neck) - 0.9 * self.neck

    def __call__(self, neutral: np.ndarray, views: list[View]) -> np.ndarray:
        """One byte per surface particle; EMPTY where nothing applies."""
        total = np.zeros(len(self.at), np.float32)
        weight = np.zeros_like(total)
        for view in views:
            d, w = self.read(view, neutral)
            d = np.clip(d, *RANGE)
            total += d * w * w                              # the most frontal look at each spot dominates, which keeps it sharp
            weight += w * w
        value = total / np.maximum(weight, 1e-6)
        sure = np.clip(weight / 0.12, 0, 1)
        flat, flat_w = np.zeros(NUM_VERTICES), np.zeros(NUM_VERTICES)
        for c in range(3):
            share = self.bary[:, c] * sure
            flat += np.bincount(self.corners[:, c], value * share, NUM_VERTICES)
            flat_w += np.bincount(self.corners[:, c], share, NUM_VERTICES)
        known = np.clip(flat_w / 0.6, 0, 1)
        wide = self.spread(flat / np.maximum(flat_w, 1e-6), known)
        value = value * sure + self.blend(wide.astype(np.float32)) * (1 - sure)
        value = self.soften(value, wide)
        out = np.full(self.count, EMPTY, np.uint8)
        out[self.at] = np.clip(np.round(MIDDLE + value * STEPS), 1, 255).astype(np.uint8)
        return out
