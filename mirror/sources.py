"""Where frames come from: the webcam, or a synthetic GNM performer for --demo."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .assets import path_of
from .fit import IDENTITY_MODES, Camera, Fit
from .gnm import HEAD, LEFT_EYE, RIGHT_EYE, Head, rotation
from .vision import Points


@dataclass
class Frame:
    id: int
    t: float                    # perf_counter when the frame was handed over by the driver
    bgr: np.ndarray | None
    points: Points | None = None
    faces: int | None = None


class Webcam:
    """Owns the camera. Keeps the newest frame only and reopens the device after a disconnect."""

    BACKENDS = {"dshow": [cv2.CAP_DSHOW], "msmf": [cv2.CAP_MSMF], "auto": [cv2.CAP_MSMF, cv2.CAP_DSHOW]}

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.error = "opening camera"
        self.format = ""
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True, name="camera")
        self._thread.start()

    def _open(self):
        c = self.cfg
        for backend in self.BACKENDS[c["backend"]]:
            if backend == cv2.CAP_MSMF:                     # some webcams reach 30 pictures per second in HD only this way
                cap = cv2.VideoCapture(c["device"], backend, [cv2.CAP_PROP_FRAME_WIDTH, c["width"], cv2.CAP_PROP_FRAME_HEIGHT,
                                                              c["height"], cv2.CAP_PROP_FPS, c["fps"]])
            else:
                cap = cv2.VideoCapture(c["device"], backend)
            if cap.isOpened() and backend != cv2.CAP_MSMF:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
                cap.set(cv2.CAP_PROP_FPS, c["fps"])
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                ok, image = cap.read()
                if ok and image is not None:
                    self.format = f"{image.shape[1]}x{image.shape[0]} via {cap.getBackendName()}"
                    return cap
            cap.release()
        return None

    def _loop(self) -> None:
        cap, count, failures, signature = None, 0, 0, None
        while not self._stop:
            if cap is None:
                cap = self._open()
                if cap is None:
                    self.error = f"camera {self.cfg['device']} not available"
                    for _ in range(10):
                        if self._stop:
                            break
                        time.sleep(0.1)
                    continue
                failures = 0
            ok, image = cap.read()
            t = time.perf_counter()
            if not ok or image is None:
                failures += 1
                if failures > 10:
                    self.error = "camera stopped sending frames"
                    cap.release()
                    cap = None
                time.sleep(0.01)
                continue
            failures = 0
            # A live sensor never repeats a frame exactly; a frozen driver does.
            print_ = image[::16, ::16].tobytes()
            if print_ == signature:
                self.error = "camera image is frozen"
                continue
            signature, self.error = print_, ""
            count += 1
            with self._cond:
                self._frame = Frame(count, t, image)
                self._cond.notify()
        if cap is not None:
            cap.release()

    def next(self, timeout: float) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: self._frame is not None, timeout)
            f, self._frame = self._frame, None
            return f

    def close(self) -> None:
        self._stop = True
        self._thread.join(4)


def openxr_coefficients(head: Head) -> dict[str, np.ndarray]:
    """Each named OpenXR shape expressed in the kept PCA basis (least squares over the mesh)."""
    d = np.load(path_of("gnm_openxr_head.npz"))
    a = head.expression_basis
    gram = (a @ a.T).astype(np.float64)
    gram[np.diag_indices_from(gram)] += 1e-7
    b = d["expression_basis"].reshape(68, -1)
    c = np.linalg.solve(gram, (a @ b.T).astype(np.float64)).T
    return {str(n): v.astype(np.float32) for n, v in zip(d["expression_names"], c)}


def ramp(t: float, a: float, b: float) -> float:
    x = np.clip((t - a) / (b - a), 0, 1)
    return float(x * x * (3 - 2 * x))


class Performer:
    """Scripted synthetic participant. Not a recording of anyone."""

    LOOP = 24.0
    # time, yaw, pitch, roll (degrees), {channel: strength}; yaw > 0 is the performer's left
    KEYS = [
        (0.0, 0, 0, 0, {}),
        (1.2, 12, 0, 0, dict(lip_corner_puller_l=.9, lip_corner_puller_r=.9, upper_lip_raiser_l=.4, upper_lip_raiser_r=.4, lower_lip_depressor_l=.5, lower_lip_depressor_r=.5, cheek_raiser_l=.5, cheek_raiser_r=.5, jaw_drop=.12)),
        (3.2, -22, 0, 3, dict(lip_corner_puller_l=.9, lip_corner_puller_r=.9, upper_lip_raiser_l=.4, upper_lip_raiser_r=.4, lower_lip_depressor_l=.5, lower_lip_depressor_r=.5, cheek_raiser_l=.5, cheek_raiser_r=.5, jaw_drop=.12)),
        (4.6, 0, 0, 0, dict(lip_funneler_lb=.8, lip_funneler_lt=.8, lip_funneler_rb=.8, lip_funneler_rt=.8, lip_pucker_l=.5, lip_pucker_r=.5, jaw_drop=.25)),
        (6.4, 10, 0, 0, dict(lip_funneler_lb=.8, lip_funneler_lt=.8, lip_funneler_rb=.8, lip_funneler_rt=.8, lip_pucker_l=.5, lip_pucker_r=.5, jaw_drop=.25)),
        (7.4, 0, 0, 0, {}),
        (8.0, 0, 0, 0, dict(eyes_closed_l=1, eyes_closed_r=1)),
        (8.4, 0, 0, 0, {}),
        (9.4, 28, 0, 0, dict(jaw_drop=.8)),
        (11.2, 60, 0, 0, dict(jaw_drop=.85)),
        (12.4, 72, 0, 0, dict(jaw_drop=.2)),
        (13.6, 20, 0, 0, {}),
        (14.4, -45, 0, 0, dict(outer_brow_raiser_l=.8, outer_brow_raiser_r=.8, inner_brow_raiser_l=.8, inner_brow_raiser_r=.8)),
        (15.6, 0, 12, 0, {}),
        (16.6, 0, -12, 0, {}),
        (17.8, 5, 0, 24, dict(lip_corner_puller_l=.7)),
        (19.6, 0, 0, -20, dict(lip_corner_puller_r=.7)),
        (21.0, 0, 0, 0, {}),
        (24.0, 0, 0, 0, {}),
    ]
    CALIBRATION = [(0.0, 0), (0.9, 0), (1.7, 32), (2.1, 32), (3.2, 0), (3.5, 0), (4.4, -32), (4.8, -32), (5.8, 0), (9e9, 0)]

    def __init__(self, head: Head, camera: Camera, seed: int = 1) -> None:
        self.head, self.camera = head, camera
        self.channels = openxr_coefficients(head)
        self.rng = np.random.default_rng(seed)
        self.basis = head.expression_basis.reshape(head.num_expression, -1, 3)[:, head.landmarks.vertices]
        self.new_person()

    def new_person(self) -> None:
        z = self.rng.normal(0, 1.1, IDENTITY_MODES)
        self.identity = np.clip(z, -2.2, 2.2).astype(np.float32)
        self.neutral, self.joints = self.head.neutral(self.identity)

    def expression(self, **channels: float) -> np.ndarray:
        e = np.zeros(self.head.num_expression, np.float32)
        for name, value in channels.items():
            e += value * self.channels[name]
        return e

    def pose_fit(self, yaw=0.0, pitch=0.0, roll=0.0, gaze=(0, 0), **channels) -> Fit:
        r = rotation([0, 0, np.radians(roll)]) @ rotation([0, np.radians(yaw), 0]) @ rotation([np.radians(pitch), 0, 0])
        anchor = np.array([0, -0.05, -0.62])                       # neck joint in view space
        return Fit(r, anchor - r @ self.joints[HEAD], self.expression(**channels), np.array([*gaze, *gaze], float))

    def at(self, t: float) -> Fit:
        t %= self.LOOP
        for a, b in zip(self.KEYS, self.KEYS[1:]):
            if a[0] <= t <= b[0]:
                k = ramp(t, a[0], b[0])
                mix = {n: a[4].get(n, 0) * (1 - k) + b[4].get(n, 0) * k for n in {*a[4], *b[4]}}
                y, p, r = (a[i] * (1 - k) + b[i] * k for i in (1, 2, 3))
                return self.pose_fit(y, p, r, (0.05 * np.sin(t * 1.7), 0.12 * np.sin(t * 1.1)), **mix)
        return self.pose_fit()

    def scanning(self, t: float) -> Fit:
        for (a, ya), (b, yb) in zip(self.CALIBRATION, self.CALIBRATION[1:]):
            if a <= t <= b:
                k = ramp(t, a, b)
                return self.pose_fit(ya * (1 - k) + yb * k)
        return self.pose_fit()

    def landmarks(self, fit: Fit, noise: float = 0.6) -> Points:
        """Exactly what the network would report for this head, plus noise."""
        h, lm = self.head, self.head.landmarks.vertices
        p = self.neutral[lm] + np.tensordot(fit.expression.astype(np.float32), self.basis, 1)
        w = h.weights[lm]
        for eye, (gx, gy) in ((LEFT_EYE, fit.gaze[:2]), (RIGHT_EYE, fit.gaze[2:])):
            m = w[:, eye] > 0.5
            c = self.joints[eye]
            p[m] = (p[m] - c) @ rotation([gx, gy, 0]).T + c
        xy = self.camera.project(p @ fit.rotation.T + fit.translation)
        xy = xy + self.rng.normal(0, noise, xy.shape)
        return Points(xy.astype(np.float32), np.full(len(xy), 1.6, np.float32))


class DemoSource:
    """Same interface as Webcam, driven by `phase`, which the tracker sets from its state."""

    error = ""
    format = "synthetic GNM performer"

    def __init__(self, head: Head, camera: Camera, fps: int) -> None:
        self.performer = Performer(head, camera)
        self.period = 1 / fps
        self.count = 0
        self.due = time.perf_counter()
        self.scanning = False
        self.start = self.due

    def phase(self, scanning: bool, live: bool) -> None:
        if scanning and not self.scanning:
            self.performer.new_person()
            self.start = time.perf_counter()
        elif self.scanning and live:
            self.start = time.perf_counter()
        if scanning or live:
            self.scanning = scanning

    def next(self, timeout: float) -> Frame:
        self.due = max(self.due + self.period, time.perf_counter() - self.period)
        time.sleep(max(self.due - time.perf_counter(), 0))
        t = time.perf_counter()
        fit = self.performer.scanning(t - self.start) if self.scanning else self.performer.at(max(t - self.start - 1.4, 0))
        self.count += 1
        return Frame(self.count, t, None, self.performer.landmarks(fit), 1)

    def close(self) -> None:
        pass
