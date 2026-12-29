"""Eyelids and gaze for every camera picture.

The precise landmark network answers about six times a second and a blink lasts 0.15 s, so blinks fall between its
answers; and even on the right picture it leaves the lids half open. A small face mesh network (MediaPipe,
478 points, a few milliseconds) looks at every picture instead. Its numbers mean something different for every
person, so each eye is compared with how it looked, open, during the scan.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from .assets import network
from .fit import Fit, Unrest, one_pole
from .gnm import LEFT_EYE, RIGHT_EYE, Head

SIZE = 256
# Face mesh indices, the subject's left eye first: upper lid, lower lid, iris centre, outer corner.
LIDS = ((386, 374), (159, 145))
IRIS = (473, 468)
CORNER = (263, 33)
INNER = (362, 133)
NARROW = 0.045              # lid distance as a share of the face width: less than this is a closed eye, not a narrow one
SHUT = 0.30                 # share of the open lid distance that already means closed
GAZE_ZONE, GAZE_WIDEST = np.array([1.6, 1.3]), np.array([6.0, 4.5])      # degrees up and down, and sideways; smaller changes are grain
GAZE_GRAIN = 3.5
LID_ZONE, LID_WIDEST = 0.07, 0.22      # the same for the opening of the lids, as a share
PITCH_GAIN = 1.15           # the fast mesh shows only part of an upward or downward look
SLOW_PITCH, SLOW_YAW = 40, 3000       # milliseconds after which the fitted head is believed instead: soon for up and down, where the iris
                            # reading is weak, but later (up to 0.8 s) the more grain the fitted head has
CARRY = 4                   # face mesh points that share in moving one GNM landmark


class FaceMesh:
    """One forward pass per picture; the crop follows the last result."""

    def __init__(self, threads: int = 2) -> None:
        self._net = network("face_mesh.tflite", threads)
        self._net.allocate_tensors()
        self._in = self._net.get_input_details()[0]["index"]
        out = {d["name"]: d["index"] for d in self._net.get_output_details()}
        self._points, self._present = out["Identity"], out["Identity_1"]
        self.reset()

    def reset(self) -> None:
        self._crop: tuple[np.ndarray, float, float] | None = None
        self._middle: np.ndarray | None = None

    def __call__(self, bgr: np.ndarray, box: tuple[float, float, float] | None) -> np.ndarray | None:
        """(478, 2) pixels, or None when no face is recognised. `box` = centre and side, used to start."""
        if self._crop is None:
            if box is None:
                return None
            self._crop = np.array(box[:2], float), box[2] * 1.05, 0.0
        centre, side, angle = self._crop
        k = SIZE / side
        r = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]) * k
        shift = SIZE / 2 - r @ centre
        x = cv2.warpAffine(bgr, np.column_stack([r, shift]), (SIZE, SIZE), flags=cv2.INTER_AREA if k < 0.6 else cv2.INTER_LINEAR)
        self._net.set_tensor(self._in, x[None, :, :, ::-1].astype(np.float32) / 255)
        self._net.invoke()
        if float(self._net.get_tensor(self._present).ravel()[0]) < 0:
            self.reset()
            return None
        p = (self._net.get_tensor(self._points).reshape(478, 3)[:, :2] - shift) @ np.linalg.inv(r).T
        across = p[263] - p[33]
        angle = float(np.arctan2(across[1], across[0]))
        turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        q = p @ turn.T
        lo, hi = q.min(0), q.max(0)
        middle = turn.T @ ((lo + hi) / 2)
        ahead = 0 if self._middle is None else 0.8 * (middle - self._middle)       # a face that moves fast would leave the crop
        self._middle = middle
        self._crop = middle + ahead, float((hi - lo).max() * 1.5), angle
        return p.astype(np.float32)


def closest(points: np.ndarray, others: np.ndarray, count: int = CARRY) -> tuple[np.ndarray, np.ndarray]:
    """Distances to, and numbers of, the nearest of `others`."""
    middle = others.mean(0)
    a, b = (points - middle).astype(np.float32), (others - middle).astype(np.float32)
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * (a @ b.T)
    i = np.argpartition(d, count, axis=1)[:, :count]
    return np.sqrt(np.maximum(np.take_along_axis(d, i, 1), 0)), i


def nearest(points: np.ndarray, mesh: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Face mesh neighbours of each landmark, their shares, and whether they are close enough to speak for it."""
    d, i = closest(points, mesh)
    size = np.linalg.norm(np.ptp(mesh, axis=0))
    w = 1 / (d + 0.012 * size) ** 2
    return i, (w / w.sum(1, keepdims=True)).astype(np.float32), d.min(1) < 0.05 * size


def share(change: float, zone: float) -> float:
    """How much of a change to follow: nothing inside the calm zone, nearly all of a glance or a blink."""
    return 1 - 1 / max(change / zone, 1.0) ** 2


class Eyes:
    """Measures how open each eye is, and sets the lids and eyeballs of a fitted head to match."""

    def __init__(self, head: Head, close: dict[str, np.ndarray]) -> None:
        self.head = head
        v, j = head.template, head.template_joints
        skin = np.flatnonzero(head.group("skin_exterior"))
        rows = []
        for eye in (LEFT_EYE, RIGHT_EYE):                   # lid margin above and below the middle of each eye
            c = j[eye]
            m = skin[(np.linalg.norm(v[skin] - c, axis=1) < 0.0165) & (np.abs(v[skin, 0] - c[0]) < 0.004) & (v[skin, 2] > c[2] + 0.008)]
            up, low = m[v[m, 1] > c[1]], m[v[m, 1] <= c[1]]
            rows.append((up[np.argsort(v[up, 1])[:5]], low[np.argsort(-v[low, 1])[:5]]))
        self.rows = rows
        # For the gaze: the middle between the corners of each eye, seen from the centre of the eyeball, and how far out the iris is.
        self.centres, self.middle = j[[LEFT_EYE, RIGHT_EYE]], []
        for eye, side in ((LEFT_EYE, "left"), (RIGHT_EYE, "right")):
            ball = v[head.group(f"{side}_eye") & head.group("scleras")]
            around = skin[np.linalg.norm(v[skin] - j[eye], axis=1) < 0.022]
            lid = around[np.linalg.norm(v[around][:, None] - ball[None], axis=2).min(1) < 0.0016]
            ends = lid[np.argmin(np.abs(v[lid, 0]))], lid[np.argmax(np.abs(v[lid, 0]))]
            self.middle.append((v[ends[0]] + v[ends[1]]) / 2 - j[eye])
        self.radius = float(v[head.group("left_eye") & head.group("irises")].mean(0)[2] - j[LEFT_EYE][2])
        basis = head.expression_basis.reshape(head.num_expression, -1, 3)[:, :, 1]
        self.gain = np.stack([basis[:, a].mean(1) - basis[:, b].mean(1) for a, b in rows])        # lid distance per coefficient
        self.close = np.stack([close["eyes_closed_l"], close["eyes_closed_r"]])
        self.travel = np.einsum("ij,ij->i", self.gain, self.close)                               # change of distance by a full closure
        self.reset()

    def reset(self) -> None:
        self.samples: list[np.ndarray] = []
        self.wide: np.ndarray | None = None                 # measured lid distance with open eyes
        self.shut = np.full(2, SHUT)
        self.dips: list[deque[float]] = [deque(maxlen=7), deque(maxlen=7)]
        self.low = np.ones(2)
        self.open = self.shown = np.ones(2)
        self.gaze: np.ndarray | None = None
        self.gaze_t = 0.0
        self.look: np.ndarray | None = None                 # (2, 2) pitch and yaw of each eye in this picture
        self.slow, self.count = np.zeros((2, 2)), 0         # what the fitted head says about the gaze on average, minus the reading
        self.trusted = np.ones(2)
        self.unrest, self.before, self.clock = Unrest(5), None, 0.0
        self.calm = 1.0

    @staticmethod
    def distance(mesh: np.ndarray, fit: Fit) -> np.ndarray:
        """Lid distances relative to the width of the face, with the turn of the head taken out."""
        r = fit.rotation
        width = np.linalg.norm(mesh[CORNER[0]] - mesh[CORNER[1]]) / max(np.linalg.norm(r[:2, 0]), 0.35)
        height = max(np.linalg.norm(r[:2, 1]), 0.5)
        return np.array([np.linalg.norm(mesh[a] - mesh[b]) for a, b in LIDS]) / width / height

    def learn(self, mesh: np.ndarray, fit: Fit) -> None:
        """During the scan: remember how these eyes look."""
        self.samples.append(self.distance(mesh, fit))
        del self.samples[:-300]

    def finish(self) -> None:
        if len(self.samples) >= 5:
            self.wide = np.maximum(np.percentile(np.array(self.samples), 65, axis=0), NARROW)
        self.samples = []

    def reading(self, mesh: np.ndarray, fit: Fit, focal: float) -> np.ndarray:
        """Pitch and yaw of each eye, from where the iris lies between the corners of the eye.

        Both are neighbours in the picture, so grain in the pose of the head cannot make the eyes tremble."""
        out, r = np.zeros((2, 2)), fit.rotation
        for e in (0, 1):
            at = r @ self.centres[e] + fit.translation
            scale, see = -at[2] / focal, r[:2] - np.outer(at[:2] / at[2], r[2])                  # metres per pixel; how the camera sees the eye from its side
            off = (mesh[IRIS[e]] - (mesh[CORNER[e]] + mesh[INNER[e]]) / 2) * (scale, -scale)
            for _ in range(3):                              # the iris lies in front of the corners: turning the head shifts it as well
                deep = self.radius * np.cos(out[e, 0]) * np.cos(out[e, 1]) - self.middle[e][2]
                x, y = np.linalg.solve(see[:, :2], off - see[:, 2] * deep) + self.middle[e][:2]
                out[e] = -np.arcsin(np.clip(y / self.radius, -0.7, 0.7)), np.arcsin(np.clip(x / self.radius, -0.7, 0.7))
        return out * (PITCH_GAIN, 1)

    def measure(self, mesh: np.ndarray, fit: Fit, dt: float, calm: float = 1.0, focal: float | None = None) -> np.ndarray:
        """1 = as open as during the scan, 0 = closed. `calm`: how far a picture of the moving head can be believed."""
        self.calm = max(calm, 0.15)
        self.look, yaw = None, fit.angles()[0]
        self.trusted = np.clip((48 - np.array([-yaw, yaw])) / 22, 0.02, 1)                       # the eye on the far side is seen from the edge
        if focal and abs(yaw) < 60:
            read = self.reading(mesh, fit, focal)
            if self.shown.min() > 0.6 or not self.count:
                self.count += 1
                ease = np.maximum([one_pole(dt, float(np.clip(SLOW_PITCH * (self.unrest.grain[4] / 0.3) ** 1.5, SLOW_PITCH, 800))), one_pole(dt, SLOW_YAW)], 1 / self.count)
                self.slow = self.slow + (fit.gaze.reshape(2, 2) - read - self.slow) * ease
            self.look = read + self.slow
        if self.wide is None:
            self.open = np.ones(2)
            return self.open
        ratio = self.distance(mesh, fit) / self.wide
        now = np.concatenate([np.degrees(self.trusted @ self.look / self.trusted.sum()) if self.look is not None else np.zeros(2), ratio, np.degrees(fit.gaze[[0, 2]].mean(keepdims=True))])
        if self.before is not None:
            self.clock += dt
            step = now - self.before
            self.unrest(self.clock, dt, [step[i:i + 1] for i in range(5)], np.zeros(6))
        self.before = now
        for e in (0, 1):
            if ratio[e] < 0.6:                              # the bottom of each blink shows what "closed" reads for this eye
                self.low[e] = min(self.low[e], ratio[e])
            elif self.low[e] < 0.55:
                self.dips[e].append(self.low[e])
                self.low[e] = 1
                if len(self.dips[e]) >= 3:
                    self.shut[e] = np.clip(np.median(self.dips[e]) * 1.12, 0.22, 0.48)
            if 0.8 < ratio[e] < 1.25:                       # slow drift of light and posture
                self.wide[e] *= 1 + (ratio[e] - 1) * min(dt / 25, 1)
            elif ratio[e] >= 1.25:                          # scanned with half closed eyes
                self.wide[e] *= 1 + 0.25 * min(dt / 4, 1)
        self.open = np.clip((ratio - self.shut) / (0.94 - self.shut), 0, 1.3)
        if abs(yaw) > 38:                                   # the far eye cannot be measured; it copies the near one
            far = 1 if yaw > 0 else 0
            self.open[far] = self.open[1 - far]
        zone = np.clip(4 * self.unrest.grain[2:4], LID_ZONE, LID_WIDEST)
        off = self.open - self.shown
        self.open = self.shown = self.shown + off * np.maximum([share(abs(x), z) for x, z in zip(off, zone)], one_pole(dt, 700)) * self.calm   # a blink passes, grain does not
        return self.open

    def apply(self, fit: Fit, neutral: np.ndarray, t: float) -> Fit:
        """Lids to the measured opening; both eyes looking the same way; no gaze jump while the iris is covered."""
        wide = np.array([neutral[a, 1].mean() - neutral[b, 1].mean() for a, b in self.rows])
        now = wide + self.gain @ fit.expression
        o = np.minimum(self.open, 1)
        want = wide + self.travel * (1 - o)
        x = np.clip((o - 0.72) / 0.22, 0, 1)
        need = np.clip((now - want) / -self.travel, -0.8, 1.6) * (1 - x * x * (3 - 2 * x))   # wide-open eyes keep the fitted shape
        expression = fit.expression + need @ self.close
        seen = np.clip((self.open - 0.30) / 0.35, 0, 1)
        g = fit.gaze.reshape(2, 2) if self.look is None else self.look
        if self.gaze is None or t - self.gaze_t > 0.5:
            self.gaze = g.copy()
        elif seen.max() > 0:
            weight = (seen + 1e-3) * self.trusted
            both, dt = weight @ g / weight.sum(), t - self.gaze_t
            mean = self.gaze.mean(0)
            step = float(np.degrees(np.linalg.norm(both - mean)))
            zone = np.clip(GAZE_GRAIN * self.unrest.grain[:2], GAZE_ZONE, GAZE_WIDEST)
            beyond = float(np.linalg.norm(np.degrees(both - mean) / zone))
            a = one_pole(dt, 70 / (1 + step / 1.2)) * share(beyond, 1.0) + one_pole(dt, 1500)
            apart = self.gaze - mean                        # people converge a little; most of the difference is noise
            apart = apart + (0.3 * (g - both) * seen.min() * self.trusted.min() - apart) * one_pole(dt, 600)
            self.gaze = mean + (both - mean) * min(a, 1) * seen.max() * self.calm + apart
        self.gaze_t = t
        return replace(fit, expression=expression, gaze=self.gaze.ravel().copy())
