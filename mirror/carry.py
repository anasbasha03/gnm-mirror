"""Where the landmarks are in the present picture, given a precise answer about an earlier one.

The precise network answers four times a second about a picture that is already 0.3 s old. The fast face mesh sees every
picture afresh, also a blurred one, but its points mean something else. So each answer is used to pin the mesh points
onto the fitted head. From then on the mesh alone tells how the head has turned and moved, and what is left over between
the pinned points and the mesh is the change of expression. Nothing is added up from picture to picture, so quick
movement cannot make the points slide off the face.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .expression import Translator
from .eyes import IRIS, closest, nearest
from .fit import Camera, Fit, Fitter, face_size
from .gnm import rotation

FAR = 0.45                  # radians
LOOSE = 0.045               # of face size: mesh points this far off, after the best pose, mean the mesh is not on the face


@dataclass
class Pins:
    """One precise answer, and the fast mesh of the very same picture."""
    points: np.ndarray      # (729, 2) the answer
    sigma: np.ndarray
    fit: Fit
    shape: np.ndarray       # (729, 3) landmarks in head space, with this expression
    rest: np.ndarray        # (729, 2) answer minus fitted head
    mesh: np.ndarray        # (478, 3) mesh points in head space
    weight: np.ndarray      # (478,) how much each says about the pose
    clear: np.ndarray       # (478,) how well the picture itself showed them; the others are remembered
    near: tuple             # mesh neighbours of each landmark
    camera: Camera
    fitter: Fitter
    known: tuple[np.ndarray, np.ndarray]
    translate: np.ndarray | None = None     # (E, 956) mesh movement in millimetres to change of expression
    zero: np.ndarray | None = None          # (956,) what is left over in the pinned picture itself


class Carry:
    def __init__(self, fitter: Fitter, lids: np.ndarray, balls) -> None:
        travel = np.linalg.norm(fitter.expr, axis=2).sum(0)
        self.stiff = 1 / (1 + (travel / np.median(travel[fitter.face])) ** 2) * (fitter.trust > 0)      # low where expressions move the skin
        self.lids, self.balls = lids, balls
        self.translator = Translator(fitter)
        self.pins: Pins | None = None
        self.pose: tuple[np.ndarray, np.ndarray] | None = None
        self.said: np.ndarray | None = None                 # change of expression since the pinned picture, as the mesh shows it
        self.known = np.zeros((478, 3), np.float32), np.zeros(478, np.float32)       # every mesh point where it was seen best so far

    def reset(self) -> None:
        self.pins = self.pose = self.said = None
        self.known = np.zeros((478, 3), np.float32), np.zeros(478, np.float32)

    def pin(self, fitter: Fitter, points: np.ndarray, sigma: np.ndarray, mesh: np.ndarray, previous: Fit | None) -> bool:
        """Start from this answer. `mesh` belongs to the picture `points` were found in."""
        return self.adopt(self.prepare(fitter, points, sigma, mesh, previous, self.known))

    def adopt(self, pins: Pins | None) -> bool:
        if pins is None:
            return False
        self.pins, self.known = pins, pins.known
        return True

    def prepare(self, fitter: Fitter, points: np.ndarray, sigma: np.ndarray, mesh: np.ndarray, previous: Fit | None, known) -> Pins | None:
        """The slow part of `pin`; changes nothing, so another thread may do it."""
        fit = fitter.track(points, sigma, previous, 2)
        if (fit is None or fit.error > 0.02) and previous is not None:
            fit = fitter.track(points, sigma, None)
        if fit is None or fit.error > 0.03:
            return None
        c = fitter.camera
        shape = fitter.points + (fit.expression.astype(np.float32) @ fitter.expr_flat).reshape(-1, 3)
        view = shape @ fit.rotation.T + fit.translation
        at, facing = fitter.landmarks(fit)
        seen = np.flatnonzero((facing > 0.1) & (fitter.trust > 0))
        i, w, close = nearest(mesh, at[seen])
        depth = (-view[seen, 2][i] * w).sum(1)
        lifted = np.stack([(mesh[:, 0] - c.width / 2) * depth / c.focal, (c.height / 2 - mesh[:, 1]) * depth / c.focal, -depth], 1)
        lifted = ((lifted - fit.translation) @ fit.rotation).astype(np.float32)
        clear = (close * np.clip(((facing[seen][i] * w).sum(1) - 0.1) / 0.5, 0, 1)).astype(np.float32)      # how well this picture shows the spot
        # A quick turn brings out the side this picture does not show; those points are remembered from earlier answers.
        place, sure = known
        share = np.where(clear > 0.7 * sure, clear / np.maximum(clear + 2 * sure, 1e-6), 0)
        place = place + share[:, None] * (lifted - place)
        sure = np.maximum(sure * 0.995, clear)
        here = clear > 0.5
        weight = np.einsum("ij,ij->i", self.stiff[self.owner(shape, place, lifted, here)], w * 0 + 0.25) * np.where(here, clear, sure)
        pins = Pins(points, sigma, fit, shape.astype(np.float32), points - at, np.where(here[:, None], lifted, place),
                    weight.astype(np.float32), np.where(here, clear, 0), nearest(points, mesh), c,
                    fitter, (place, sure))
        pins.translate = self.translator(fitter, pins.shape, pins.mesh, pins.clear)
        r, t, _ = self.solve(mesh, (fit.rotation, fit.translation), pins)
        pins.zero = self.over(mesh, pins, r, t)[1]
        return pins

    @staticmethod
    def over(mesh: np.ndarray, p: Pins, r: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What turning and moving the head do not explain: in pixels, and in millimetres on the face (x right, y up)."""
        left = mesh - p.camera.project(p.mesh @ r.T + t)
        flat = left * (-t[2] / p.camera.focal * 1000) * (1, -1)
        roll = np.arctan2(r[1, 0], r[1, 1])
        c, s = np.cos(roll), np.sin(roll)
        return left, (flat @ np.array([[c, -s], [s, c]])).ravel().astype(np.float32)

    @staticmethod
    def owner(shape: np.ndarray, place: np.ndarray, lifted: np.ndarray, here: np.ndarray) -> np.ndarray:
        """The four landmarks next to each mesh point on the head."""
        return closest(np.where(here[:, None], lifted, place), shape)[1]

    def solve(self, mesh: np.ndarray, start: tuple[np.ndarray, np.ndarray], pins: Pins | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        """Rotation and translation that bring the pinned points onto the mesh; robust Gauss-Newton."""
        p = pins or self.pins
        c = p.camera
        r, t = start
        size = face_size(mesh)
        error = 9.0
        for _ in range(6):
            rm = p.mesh @ r.T
            v = rm + t
            d = np.maximum(-v[:, 2], 0.05)
            x, y = v[:, 0] / d, v[:, 1] / d
            e = np.stack([c.width / 2 + c.focal * x, c.height / 2 - c.focal * y], 1) - mesh
            off = np.linalg.norm(e, axis=1) / size
            scale = max(1.5 * float(np.median(off[p.weight > 0])), 0.004)
            w = p.weight / (1 + (off / scale) ** 2)
            error = float((off * w).sum() / max(w.sum(), 1e-6))
            f = c.focal / d
            zero = np.zeros_like(f)
            j = []
            for form in (np.stack([f, zero, f * x], 1), np.stack([zero, -f, -f * y], 1)):
                j.append(np.column_stack([np.cross(rm, form), form]))
            j = np.concatenate(j)
            ww = np.concatenate([w, w])
            a = (j * ww[:, None]).T @ j
            a[np.diag_indices(6)] += 1e-6 * np.trace(a) / 6 + 1e-9
            step = np.linalg.solve(a, -(j * ww[:, None]).T @ np.concatenate([e[:, 0], e[:, 1]]))
            n = np.linalg.norm(step[:3])
            r, t = rotation(step[:3] * min(1, 0.6 / max(n, 1e-9))) @ r, t + step[3:]
            if n < 2e-4 and np.linalg.norm(step[3:]) < 1e-4:
                break
        return r, t, error

    def __call__(self, mesh: np.ndarray) -> np.ndarray | None:
        """The landmarks in the picture `mesh` was measured in; None when the two do not fit together."""
        p = self.pins
        if p is None:
            return None
        home = (p.fit.rotation, p.fit.translation)
        r, t, error = self.solve(mesh, self.pose or home)
        if error > LOOSE and self.pose is not None:
            r, t, error = self.solve(mesh, home)
        if error > LOOSE or not -5 < t[2] < -0.1:
            self.pose = None
            return None
        self.pose = r, t
        c = p.camera
        turned = replace(p.fit, rotation=r, translation=t)
        zoom = p.fit.translation[2] / t[2]
        left, flat = self.over(mesh, p, r, t)                       # the expression
        # The mesh distorts a little as the head turns, so the further it is from the pinned picture, the less of this is believed.
        turned_by = np.arccos(np.clip((np.trace(r @ p.fit.rotation.T) - 1) / 2, -1, 1))
        calm = np.float32(np.exp(-(turned_by / FAR) ** 2))
        self.said = p.translate @ (flat - p.zero) * calm if p.translate is not None else None
        i, w, _ = p.near
        left = (left[i] * (w * p.clear[i])[..., None]).sum(1) * calm
        out = c.project(p.shape @ turned.rotation.T + turned.translation) + p.rest * zoom
        for ball, iris in zip(self.balls, IRIS):
            left[ball] = calm * p.clear[iris] * (mesh[iris] - c.project(p.mesh[iris] @ r.T + t))
        return (out + left).astype(np.float32)
