"""Fit GNM to 2D landmarks: one shared identity from calibration, then pose and expression per frame.

View space is OpenGL style: +x image right, +y up, camera at the origin looking down -z.
Because every GLR landmark *is* a GNM vertex, no hand-made correspondence is involved.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import gnm
from .gnm import HEAD, LEFT_EYE, NECK, RIGHT_EYE, Head, rotation

IDENTITY_MODES = 120       # leading head-shape components solved during calibration
DATA_GAIN = 0.05           # neighbouring landmarks are correlated; this keeps the priors meaningful
SIGMA_FLOOR = 0.004        # of face size: no landmark is trusted beyond this
EXPRESSION_PRIOR = 0.55
IDENTITY_PRIOR = 0.20
GAZE_PRIOR = 0.5
FOCAL_PRIOR = 35.0         # the webcam angle is part of the scan; about +-15 % is free, more needs clear evidence
FOCAL_RANGE = 0.5          # largest change of log focal length


@dataclass
class Camera:
    width: int
    height: int
    focal: float

    @classmethod
    def from_fov(cls, width: int, height: int, fov_degrees: float) -> "Camera":
        return cls(width, height, width / 2 / np.tan(np.radians(fov_degrees) / 2))

    def project(self, view: np.ndarray) -> np.ndarray:
        depth = np.maximum(-view[..., 2], 1e-3)
        return np.stack([self.width / 2 + self.focal * view[..., 0] / depth,
                         self.height / 2 - self.focal * view[..., 1] / depth], -1)


@dataclass
class Fit:
    rotation: np.ndarray       # (3, 3) head to view
    translation: np.ndarray    # (3,) metres, view space
    expression: np.ndarray     # kept coefficients
    gaze: np.ndarray           # (4,) left pitch, left yaw, right pitch, right yaw; radians
    error: float = 0.0         # weighted rms reprojection, fraction of face size
    bite: float = 0.0          # 1 = the picture shows closed teeth, whatever the jaw seems to do

    def angles(self) -> tuple[float, float, float]:
        """Yaw, pitch, roll in degrees. Yaw is positive toward the subject's left (image right)."""
        r = self.rotation
        yaw = np.degrees(np.arctan2(r[0, 2], r[2, 2]))
        pitch = np.degrees(np.arcsin(np.clip(-r[1, 2], -1, 1)))
        roll = np.degrees(np.arctan2(r[1, 0], r[1, 1]))
        return float(yaw), float(pitch), float(roll)


def face_size(points: np.ndarray) -> float:
    return float(max(np.ptp(points[:, 0]), np.ptp(points[:, 1]), 1.0))


class Fitter:
    def __init__(self, head: Head, camera: Camera) -> None:
        self.head = head
        self.use(camera)
        lm = head.landmarks.vertices
        w = head.weights[lm]
        self.eye_l, self.eye_r = w[:, LEFT_EYE] > 0.5, w[:, RIGHT_EYE] > 0.5
        neck = w[:, NECK] > 0.05
        tongue = head.group("tongue")[lm]
        ears = head.group("ears")[lm]
        self.trust = np.where(neck, 0.0, 1.0) * np.where(tongue, 0.35, 1.0) * np.where(ears, 0.5, 1.0)
        self.face = ~neck & ~tongue & ~self.eye_l & ~self.eye_r          # used for size, PnP and quality
        # Skull points that barely move with expression carry the initial pose.
        travel = np.linalg.norm(head.expression_basis.reshape(len(head.kept), -1, 3)[:, lm], axis=2).sum(0)
        self.rigid = self.face & (travel < np.median(travel[self.face]))
        n = head.num_expression
        self.expr = head.expression_basis.reshape(n, -1, 3)[:, lm].astype(np.float32)       # (E, L, 3)
        self.ident = head.identity_basis[:IDENTITY_MODES].reshape(IDENTITY_MODES, -1, 3)[:, lm].astype(np.float32)
        self.expr_flat = self.expr.reshape(n, -1)
        self.expr_xyz = np.ascontiguousarray(self.expr.transpose(2, 0, 1))
        self.ident_xyz = np.ascontiguousarray(self.ident.transpose(2, 0, 1))
        self.template = head.template[lm].astype(np.float32)
        self.outward = head.normals(head.template)[lm]
        self.set_identity(np.zeros(IDENTITY_MODES, np.float32))

    def use(self, camera: Camera) -> None:
        """Set the camera. The scan may refine its focal length, starting from this one."""
        self.camera = self.nominal = camera

    def set_identity(self, identity: np.ndarray) -> None:
        self.identity = np.asarray(identity, np.float32)
        self.points = self.template + np.tensordot(self.identity, self.ident, 1)
        self.joints = self.head.template_joints + np.tensordot(
            self.identity, self.head.identity_joints[:IDENTITY_MODES], 1)

    # -- one frame ----------------------------------------------------------
    def initial(self, obs: np.ndarray, sigma: np.ndarray) -> Fit | None:
        c = self.camera
        k = np.array([[c.focal, 0, c.width / 2], [0, c.focal, c.height / 2], [0, 0, 1]], float)
        ok, rvec, tvec = cv2.solvePnP(self.points[self.rigid].astype(float), obs[self.rigid].astype(float), k, None,
                                      flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        flip = np.diag([1.0, -1.0, -1.0])
        r, t = flip @ cv2.Rodrigues(rvec)[0], flip @ tvec.ravel()
        if not np.isfinite(t).all() or t[2] > -0.1 or t[2] < -5:
            return None
        return Fit(r, t, np.zeros(self.head.num_expression), np.zeros(4))

    def _linearise(self, fit: Fit, obs, sigma, with_identity: bool, error_only: bool = False):
        """Weighted residual and Jacobian in the order [pose 6, gaze 4, expression E, identity K, log focal 1]."""
        c = self.camera
        m = self.points + (fit.expression.astype(np.float32) @ self.expr_flat).reshape(-1, 3)
        gaze_rows = []
        for mask, joint, (gx, gy) in ((self.eye_l, LEFT_EYE, fit.gaze[:2]), (self.eye_r, RIGHT_EYE, fit.gaze[2:])):
            centre = self.joints[joint]
            g = rotation([gx, gy, 0])
            local = (m[mask] - centre) @ g.T
            m[mask] = local + centre
            gaze_rows.append((mask, local))
        r = fit.rotation.astype(np.float32)
        rm = m @ r.T
        v = rm + fit.translation.astype(np.float32)
        depth = np.maximum(-v[:, 2], 0.05)
        proj = c.project(v)
        size = face_size(obs[self.face])
        s = np.maximum(sigma, SIGMA_FLOOR * size)
        res = proj - obs
        chi = np.linalg.norm(res, axis=1) / s
        weight = np.sqrt(DATA_GAIN * self.trust / (1 + (chi / 3.0) ** 2)) / s           # Cauchy
        fx = (c.focal / depth * weight).astype(np.float32)
        ax, ay = v[:, 0] / depth, v[:, 1] / depth

        rw = (res * weight[:, None]).T.ravel()
        quality = self.face
        q = 1 / s[quality] ** 2
        error = float(np.sqrt((q * (res[quality] ** 2).sum(1)).sum() / q.sum()) / size)
        if error_only:
            return None, rw, error

        # Each image coordinate is a fixed linear form of the view-space motion: d(u) = cu . dv, d(v) = cv . dv
        cu = np.stack([fx, np.zeros_like(fx), fx * ax], 1).astype(np.float32)
        cv_ = np.stack([np.zeros_like(fx), -fx, -fx * ay], 1).astype(np.float32)
        n_e = len(self.expr)
        n_i = len(self.ident) if with_identity else 0
        n_l = len(v)
        j = np.empty((10 + n_e + n_i + with_identity, 2 * n_l), np.float32)
        if with_identity:                                   # zooming moves every point away from the picture centre
            j[-1] = ((proj - (c.width / 2, c.height / 2)) * weight[:, None]).T.ravel()
        for half, form in ((slice(0, n_l), cu), (slice(n_l, None), cv_)):
            j[0, half] = form[:, 2] * rm[:, 1] - form[:, 1] * rm[:, 2]
            j[1, half] = form[:, 0] * rm[:, 2] - form[:, 2] * rm[:, 0]
            j[2, half] = form[:, 1] * rm[:, 0] - form[:, 0] * rm[:, 1]
            j[3:6, half] = form.T
            local_form = form @ r                                   # the same form in head space
            block = j[6:10, half]
            block[:] = 0
            for i, (mask, local) in enumerate(gaze_rows):
                lf = local_form[mask]
                block[2 * i, mask] = lf[:, 2] * local[:, 1] - lf[:, 1] * local[:, 2]
                block[2 * i + 1, mask] = lf[:, 0] * local[:, 2] - lf[:, 2] * local[:, 0]
            for at, basis in ((10, self.expr_xyz), (10 + n_e, self.ident_xyz if n_i else None)):
                if basis is not None:
                    out = j[at:at + basis.shape[1], half]
                    np.multiply(basis[0], local_form[:, 0], out=out)
                    out += basis[1] * local_form[:, 1]
                    out += basis[2] * local_form[:, 2]
        return j, rw, error

    def _prior(self, fit: Fit) -> tuple[np.ndarray, np.ndarray]:
        lam = np.concatenate([np.full(6, 1e-6), np.full(4, GAZE_PRIOR), np.full(len(self.expr), EXPRESSION_PRIOR)])
        value = np.concatenate([np.zeros(6), fit.gaze, fit.expression])
        return lam, value

    @staticmethod
    def _step(fit: Fit, dx: np.ndarray) -> Fit:
        w = dx[:3]
        n = np.linalg.norm(w)
        if n > 0.5:
            w = w * 0.5 / n
        gaze = np.clip(fit.gaze + dx[6:10], -0.7, 0.7)
        return replace(fit, rotation=rotation(w) @ fit.rotation, translation=fit.translation + dx[3:6], gaze=gaze,
                       expression=np.clip(fit.expression + dx[10:10 + len(fit.expression)], -5, 5))

    def landmarks(self, fit: Fit) -> tuple[np.ndarray, np.ndarray]:
        """Where the fitted head puts each landmark in the image, and how much it faces the camera (cosine)."""
        v = self.points + (fit.expression.astype(np.float32) @ self.expr_flat).reshape(-1, 3)
        view = v @ fit.rotation.T + fit.translation
        facing = np.einsum("ij,ij->i", self.outward @ fit.rotation.T, -view) / np.linalg.norm(view, axis=1)
        return self.camera.project(view), facing

    def track(self, obs: np.ndarray, sigma: np.ndarray, previous: Fit | None = None, iterations: int = 1) -> Fit | None:
        """Pose, gaze and expression for one frame with the current identity."""
        fit = previous
        if fit is None:
            fit = self.initial(obs, sigma)
            iterations = max(iterations, 6)
        if fit is None:
            return None
        for _ in range(iterations):
            j, r, _ = self._linearise(fit, obs, sigma, False)
            lam, value = self._prior(fit)
            a = (j @ j.T).astype(np.float64)
            a[np.diag_indices_from(a)] += lam
            fit = self._step(fit, np.linalg.solve(a, -(j @ r) - lam * value))
        _, _, error = self._linearise(fit, obs, sigma, False, error_only=True)
        if not (np.isfinite(error) and np.isfinite(fit.translation).all() and -5 < fit.translation[2] < -0.1):
            return None
        return replace(fit, error=error)

    # -- calibration --------------------------------------------------------
    def solve_identity(self, views: list[tuple[np.ndarray, np.ndarray]], iterations: int = 6,
                       fits: list[Fit | None] | None = None, start: np.ndarray | None = None) -> tuple[np.ndarray, list[Fit]]:
        """One identity and one focal length across views, each with its own pose, gaze and expression (Schur complement).

        Turning the head separates its proportions from the lens; `self.camera` holds the refined focal length.

        `fits` and `start` continue from an earlier solve or from the live track.
        """
        self.set_identity(np.zeros(IDENTITY_MODES, np.float32) if start is None else start)
        if start is None:
            self.camera = self.nominal
        fits = [f if f is not None else self.track(o, s) for (o, s), f in zip(views, fits or [None] * len(views))]
        kept = [(v, f) for v, f in zip(views, fits) if f is not None]
        if len(kept) < 3:
            raise ValueError("too few usable calibration views")
        views, fits = [k[0] for k in kept], [k[1] for k in kept]
        k = IDENTITY_MODES + 1
        prior = np.append(np.full(IDENTITY_MODES, IDENTITY_PRIOR), FOCAL_PRIOR) * len(views) / 4
        for _ in range(iterations):
            zoom = float(np.log(self.camera.focal / self.nominal.focal))
            s = np.diag(prior)
            b = -prior * np.append(self.identity, zoom)
            blocks = []
            for (o, sg), f in zip(views, fits):
                j, r, _ = self._linearise(f, o, sg, True)
                h = (j @ j.T).astype(np.float64)
                g = -(j @ r).astype(np.float64)
                p = len(h) - k
                lam, value = self._prior(f)
                h[np.arange(p), np.arange(p)] += lam
                g[:p] -= lam * value
                x = np.linalg.solve(h[:p, :p], np.column_stack([h[:p, p:], g[:p]]))
                blocks.append(x)
                s += h[p:, p:] - h[p:, :p] @ x[:, :k]
                b += g[p:] - h[p:, :p] @ x[:, k]
            step = np.linalg.solve(s, b)
            fits = [self._step(f, x[:, k] - x[:, :k] @ step) for x, f in zip(blocks, fits)]
            self.set_identity(np.clip(self.identity + step[:-1], -3.5, 3.5))
            zoom = float(np.clip(zoom + np.clip(step[-1], -0.25, 0.25), -FOCAL_RANGE, FOCAL_RANGE))
            self.camera = replace(self.nominal, focal=self.nominal.focal * float(np.exp(zoom)))
        fits = [replace(f, error=self._linearise(f, o, sg, False, error_only=True)[2]) for (o, sg), f in zip(views, fits)]
        return self.identity.copy(), fits

    # -- output geometry ----------------------------------------------------
    def rotations(self, fit: Fit) -> np.ndarray:
        """Joint rotations with the head alone turned (camera overlay)."""
        out = np.tile(np.eye(3), (4, 1, 1))
        out[HEAD] = fit.rotation
        out[LEFT_EYE], out[RIGHT_EYE] = rotation([*fit.gaze[:2], 0]), rotation([*fit.gaze[2:], 0])
        return out


def one_pole(dt: float, tau_ms: float) -> float:
    return 1.0 if tau_ms <= 0 else 1 - float(np.exp(-dt * 1000 / tau_ms))


# The calm zone: changes smaller than this are camera grain and breathing. The head rests instead of trembling.
HOLD_TURN = 0.016          # radians
HOLD_MOVE = np.array([0.0025, 0.0025, 0.009])      # metres; distance is the least certain
HOLD_FACE = 1.0            # millimetres on the skin, all channels of the mouth region together
GRAIN_TURN, GRAIN_FACE, WANDER = 6.0, 2.8, 2.2     # how many times the grain, and the slow wander, of this very picture the zone must be wide
SWAY = 1.6                 # calm zones: whoever wanders more than this even in the quietest seconds is moving on purpose
WIDEST = 3.5               # times the usual zone, however poor the picture
SETTLE_TURN, SETTLE_FACE = 2.5, 0.7                # seconds in which the rest is made up, too slowly to be seen
MEMORY = 6.0               # seconds; the quietest moment within them tells how much of the unrest is the picture and not the person

BLUR_TURN, BLUR_MOVE = 1.1, 0.22                   # radians and metres per second: from here on the picture blurs


def leave(change, hold):
    """Share of a change to follow: next to nothing inside `hold`, nearly all well outside it."""
    x = (np.asarray(change) / hold) ** 4
    return x / (1 + x)


def beyond(change: float, hold: float) -> float:
    """Share of a change that lies outside the calm zone. Following only that part never ends in a hop."""
    return max(0.0, 1 - hold / max(change, 1e-9))


def swaying(wander: float) -> float:
    """Breathing and swaying widen the calm zone; a person who moves all the time is not restless but wants to be followed."""
    return wander if wander < SWAY else SWAY * max(0.0, 1 - (wander - SWAY) / SWAY)


class Unrest:
    """How restless the measurements are while the person is quiet: grain from picture to picture, and slow wander."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.reset()

    def reset(self) -> None:
        self.step = self.power = self.path = None
        self.grains: deque[tuple[float, np.ndarray]] = deque()
        self.wanders: deque[tuple[float, float]] = deque()
        self.walk: deque[tuple[float, np.ndarray]] = deque()
        self.grain, self.wander = np.zeros(self.count), 0.0

    def __call__(self, t: float, dt: float, steps: list[np.ndarray], pose: np.ndarray) -> None:
        """`steps`: change of each measured group since the last picture. `pose`: turn and shift since then, in calm zones."""
        if self.step is None:
            self.step, self.path = steps, pose * 0
            return
        now = np.array([np.linalg.norm(a - b) for a, b in zip(steps, self.step)]) ** 2 / 6
        self.step = steps
        self.power = now if self.power is None else self.power + (now - self.power) * one_pole(dt, 500)
        self.keep(self.grains, t, self.power.copy())
        self.grain = np.sqrt(1.6 * np.min([g for _, g in self.grains], axis=0))
        self.path = self.path + pose
        self.walk.append((t, self.path))
        if t - self.walk[0][0] > 2.0:
            while t - self.walk[0][0] > 2.0:
                self.walk.popleft()
            spread = np.var([w for _, w in self.walk], axis=0)
            self.keep(self.wanders, t, float(max(spread[:3].sum(), spread[3:].sum())))
            self.wander = float(np.sqrt(min(w for _, w in self.wanders)))

    @staticmethod
    def keep(memory: deque, t: float, value) -> None:
        memory.append((t, value))
        while t - memory[0][0] > MEMORY:
            memory.popleft()


class Smoother:
    """Still when the person is still, and without delay when they move."""

    def __init__(self, rotation_ms: float, expression_ms: float, effect: np.ndarray | float = 1.0, regions=(slice(None),)) -> None:
        """`effect`: how far one unit of each expression channel moves the skin, in millimetres. `regions`: channels that act together."""
        self.regions = regions
        self.rotation_ms, self.expression_ms = rotation_ms, expression_ms
        self.effect = np.asarray(effect)
        self.unrest = Unrest(1 + len(regions))
        self.reset()

    def reset(self) -> None:
        self.last: Fit | None = None
        self.raw: Fit | None = None
        self.t = 0.0
        self.calm = 1.0                                     # 1 = the head rests, towards 0 = it moves so fast that its picture is blurred
        self.zone = 1.0                                     # width of the calm zone this picture quality needs
        self.spin, self.slide = np.zeros(3), np.zeros(3)    # speed of the head without the grain
        self.unrest.reset()

    def __call__(self, fit: Fit, t: float) -> Fit:
        if self.last is None or t - self.t > 0.5:
            self.reset()
            self.effect = np.broadcast_to(self.effect, fit.expression.shape)
            self.last, self.raw, self.t = fit, fit, t
            return fit
        dt = max(t - self.t, 1e-3)
        self.t = t
        step, slide = gnm.log_rotation(fit.rotation @ self.raw.rotation.T), fit.translation - self.raw.translation
        skin = (fit.expression - self.raw.expression) * self.effect
        self.unrest(t, dt, [step, *(skin[r] for r in self.regions)], np.concatenate([step / HOLD_TURN, slide / HOLD_MOVE]))
        self.raw = fit
        ease = one_pole(dt, 100)
        self.spin += (step / dt - self.spin) * ease
        self.slide += (slide / dt - self.slide) * ease

        self.zone = zone = np.clip(max(GRAIN_TURN * self.unrest.grain[0] / HOLD_TURN, WANDER * swaying(self.unrest.wander)), 1, WIDEST)
        zone /= 1 + np.linalg.norm(self.spin) / 0.5 + np.linalg.norm(self.slide[:2]) / 0.10          # closes as the head gets going
        speed = np.linalg.norm(step) / dt                                    # rad/s
        a, settle = one_pole(dt, self.rotation_ms / (1 + speed / 4)), one_pole(dt, 1000 * SETTLE_TURN)
        delta = gnm.log_rotation(fit.rotation @ self.last.rotation.T)
        turn = min(a * beyond(float(np.linalg.norm(delta)), HOLD_TURN * zone) + settle, 1)
        shift = fit.translation - self.last.translation
        move = min(a * beyond(float(np.linalg.norm(shift / HOLD_MOVE)), zone) + settle, 1)

        # In a blurred picture the lips, cheeks and brows are guesswork: they would wobble. They change slowly until the head slows down.
        calm = 1 / (1 + (speed / BLUR_TURN) ** 2 + (np.linalg.norm(slide[:2]) / dt / BLUR_MOVE) ** 2)
        self.calm = min(calm, self.calm + dt / 0.25)
        expression = self.last.expression.copy()
        settle = one_pole(dt, 1000 * SETTLE_FACE)
        for i, r in enumerate(self.regions):                # a real expression moves many channels a little; a blink must not release the mouth
            change = fit.expression[r] - expression[r]
            size = float(np.linalg.norm(change * self.effect[r]))
            hold = max(HOLD_FACE * np.sqrt(len(change) / 60), GRAIN_FACE * self.unrest.grain[1 + i])
            b = one_pole(dt, self.expression_ms / (1 + size / hold / 5))         # a clear change passes at once
            expression[r] += change * min(b * beyond(size, hold) + settle, 1) * max(self.calm, 0.06)
        self.last = replace(
            fit, rotation=rotation(delta * turn) @ self.last.rotation, translation=self.last.translation + move * shift,
            expression=expression, gaze=self.last.gaze + a * (fit.gaze - self.last.gaze))
        return self.last
