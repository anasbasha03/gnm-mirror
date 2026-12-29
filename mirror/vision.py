"""Webcam pixels to landmarks: face finder, GNM landmark network, optical flow between network results."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .assets import network, path_of
from .eyes import IRIS, nearest
from .priority import lower_this_thread

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)    # a missing camera is reported by the application
ROI = 448
EXPAND = 0.2
SLIP = 0.014                # of face size; optical flow this far off has lost its hold
STEADY = 0.020              # of face size; corrections smaller than this are eased in
QUICK = 0.25, 0.60          # face sizes per second: below, optical flow is right and the fast mesh only adds its grain; above, the mesh leads


@dataclass
class Points:
    xy: np.ndarray        # (729, 2) camera pixels
    sigma: np.ndarray     # (729,) camera pixels


def square_box(points: np.ndarray) -> tuple[float, float, float]:
    """Centre and side of the crop the network was trained with."""
    lo, hi = points.min(0), points.max(0)
    c = (lo + hi) / 2
    return float(c[0]), float(c[1]), float(max(hi - lo) * (1 + EXPAND))


class Landmarker:
    """GLR-small on the CPU (LiteRT)."""

    def __init__(self, threads: int) -> None:
        self._net = network("glr_small.tflite", threads)
        self._run = self._net.get_signature_runner("serving_default")
        self._run(image=np.zeros((1, ROI, ROI, 3), np.uint8))

    def __call__(self, bgr: np.ndarray, box: tuple[float, float, float]) -> Points:
        cx, cy, side = box
        k = ROI / side
        m = np.array([[k, 0, ROI / 2 - cx * k], [0, k, ROI / 2 - cy * k]], np.float32)
        flags = cv2.INTER_AREA if k < 0.6 else cv2.INTER_LINEAR
        crop = cv2.warpAffine(bgr, m, (ROI, ROI), flags=flags, borderMode=cv2.BORDER_CONSTANT)
        out = self._run(image=crop[None, :, :, ::-1])
        xy = (out["landmarks_pixel"][0] - ROI / 2) / k + (cx, cy)
        return Points(xy.astype(np.float32), np.sqrt(np.maximum(out["landmarks_variances"][0, :, 0], 0)) / k)


class FaceFinder:
    """YuNet: counts faces and provides the first crop."""

    WIDTH = 320

    def __init__(self, rival: float = 0.45) -> None:
        """`rival`: size, relative to the nearest face, from which a second one counts as a second participant."""
        self.rival = rival
        model = np.fromfile(path_of("yunet.onnx"), np.uint8)               # its content: OpenCV cannot open every path either
        self._net = cv2.FaceDetectorYN.create("onnx", model, np.empty(0, np.uint8), (320, 180), 0.75, 0.3, 50)

    def __call__(self, bgr: np.ndarray) -> list[tuple[float, float, float]]:
        """Crops, largest face first. Detections far smaller than the main face are ignored."""
        h, w = bgr.shape[:2]
        k = self.WIDTH / w
        small = cv2.resize(bgr, (self.WIDTH, round(h * k)), interpolation=cv2.INTER_AREA)
        self._net.setInputSize((small.shape[1], small.shape[0]))
        found = self._net.detect(small)[1]
        if found is None:
            return []
        boxes = [((x + bw / 2) / k, (y + bh / 2) / k, max(bw, bh) / k * 1.35) for x, y, bw, bh in found[:, :4]]
        boxes.sort(key=lambda b: -b[2])
        return [b for b in boxes if b[2] > self.rival * boxes[0][2]]


class NetworkThread:
    """Runs the slow network on the newest frame only; there is never a backlog."""

    def __init__(self, landmarker: Landmarker, finder: FaceFinder, per_second: float = 30.0) -> None:
        self._landmarker, self._finder = landmarker, finder
        self._period = 1 / max(per_second, 1)               # a pause between answers leaves the processor to the fast parts
        self._cond = threading.Condition()
        self._job = None
        self._result = None
        self._stop = False
        self.times: deque[float] = deque(maxlen=60)
        self._last_find = -1.0
        self.sight: tuple[float, tuple[float, float, float]] | None = None      # when and where the face finder last saw the face
        self._thread = threading.Thread(target=self._loop, daemon=True, name="landmarks")
        self._thread.start()

    def submit(self, frame_id: int, bgr: np.ndarray, box, finish=None) -> None:
        """`finish(points)` is called here, on this thread, with a new answer; what it returns is handed over with it."""
        with self._cond:
            self._job = (frame_id, bgr, box, finish)
            self._cond.notify()

    def take(self):
        """(frame_id, Points | None, faces | None, picture, what `finish` made of it) or None. `faces` is None when not counted this time."""
        with self._cond:
            r, self._result = self._result, None
            return r

    def _loop(self) -> None:
        lower_this_thread()
        began, box = 0.0, None
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._stop, max(began + self._period - time.perf_counter(), 0) if box is not None else 0)
                self._cond.wait_for(lambda: self._job is not None or self._stop)
                if self._stop:
                    return
                frame_id, bgr, box, finish = self._job
                self._job = None
            faces = None
            began = now = time.perf_counter()
            if box is None or now - self._last_find > 0.4:
                found = self._finder(bgr)
                self._last_find = now
                faces = len(found)
                self.sight = (now, found[0]) if found else None
                if box is None:
                    box = found[0] if found else None
                    first = True
                else:
                    first = False
            else:
                first = False
            points = None
            if box is not None:
                points = self._landmarker(bgr, box)
                if first:                                   # tighten the crop once before trusting it
                    points = self._landmarker(bgr, square_box(points.xy))
                self.times.append(time.perf_counter())
            extra = finish(points) if finish is not None and points is not None else None
            with self._cond:
                self._result = (frame_id, points, faces, bgr, extra)

    def rate(self) -> float:
        t = list(self.times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 2 and time.perf_counter() - t[-1] < 2 else 0.0

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self._thread.join(3)


class FlowTracker:
    """Carries network landmarks through every frame.

    A network result describes a frame that is ~100 ms old. The flow track remembers where
    each point was in that frame, so the correction is applied to where the point is now.
    """

    HEIGHT = 360
    HISTORY = 24

    def __init__(self, lids: np.ndarray | None = None, balls=()) -> None:
        """`lids`: landmarks around the eyes; `balls`: landmarks on each eyeball. The fast face mesh carries both."""
        none = np.zeros(0, int)
        self.lids, self.balls = none if lids is None else np.flatnonzero(lids), [np.flatnonzero(b) for b in balls]
        self.fast = np.zeros(729, bool)
        for i in (self.lids, *self.balls):
            self.fast[i] = True
        self.reset()

    def reset(self) -> None:
        self.previous: np.ndarray | None = None
        self.xy: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self.pending: np.ndarray | None = None
        self.history: dict[int, np.ndarray] = {}
        self.latest = -1
        self.t = 0.0
        self.seen: np.ndarray | bool = True
        self.mesh: np.ndarray | None = None                 # fast face mesh of the previous picture
        self.bond = None                                    # which of its points move which landmark
        self.gap: np.ndarray | None = None                  # how far the pinned head model has been from the track lately
        self.quick, self.dt = 0.0, 1 / 30

    def seed(self, frame_id: int, points: Points) -> None:
        """Start from a network result; motion since that frame is unknown."""
        self.seen = True
        self.xy = points.xy.copy()
        self.sigma = points.sigma.copy()
        self.pending = np.zeros_like(self.xy)
        self.history = {self.latest: self.xy.copy()}

    def gray(self, bgr: np.ndarray) -> tuple[np.ndarray, float]:
        k = self.HEIGHT / bgr.shape[0]
        small = cv2.resize(bgr, (round(bgr.shape[1] * k), self.HEIGHT), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), k

    def look(self, gray: np.ndarray, k: float):
        """Optical flow from the previous picture to this one, without applying it."""
        if self.xy is None or self.previous is None:
            return None
        p0 = (self.xy * k).astype(np.float32).reshape(-1, 1, 2)
        p1, status, err = cv2.calcOpticalFlowPyrLK(
            self.previous, gray, p0, None, winSize=(13, 13), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        return (p1 - p0).reshape(-1, 2) / k, status, err

    def advance(self, frame_id: int, gray: np.ndarray, k: float, t: float, mesh: np.ndarray | None = None, motion=None) -> None:
        if self.xy is not None and self.previous is not None:
            move, status, err = motion if motion is not None else self.look(gray, k)
            good = (status.ravel() == 1) & (err.ravel() < 30) & self.seen
            typical = np.median(move[good], 0) if good.sum() > 50 else np.zeros(2)
            size = max(np.ptp(self.xy[:, 0]), np.ptp(self.xy[:, 1]))
            good &= np.linalg.norm(move - typical, axis=1) < 0.12 * size
            move[~good] = typical
            shift = mesh - self.mesh if mesh is not None and self.mesh is not None else None
            self.dt = max(t - self.t, 1e-3)
            pace = max(float(np.sqrt((x * x).sum(1).mean())) for x in (move[good] if good.any() else typical[None], *(() if shift is None else (shift,)))) / size / self.dt
            self.quick = float(np.clip((pace - QUICK[0]) / (QUICK[1] - QUICK[0]), 0, 1))
            if shift is not None:
                # The face mesh sees each picture afresh: where optical flow slips in a quick turn, it does not.
                if self.bond is None:
                    self.bond = nearest(self.xy, self.mesh)
                i, w, close = self.bond
                carried = (shift[i] * w[..., None]).sum(1)
                slipped = close & (~good | (np.linalg.norm(move - carried, axis=1) > 0.03 * size))
                move[slipped] = carried[slipped]
                good |= slipped & self.seen
                # Lids and eyeballs move too fast and too little like a surface for optical flow.
                move[self.lids] = carried[self.lids]
                for ball, iris in zip(self.balls, IRIS):
                    move[ball] = shift[iris]
                good |= self.fast & self.seen
            # Ease corrections in over about 50 ms so they do not show as a twitch; apply large ones at once.
            far = np.median(np.linalg.norm(self.pending, axis=1)) > 0.05 * size
            blend = self.pending * (1.0 if far else 1 - float(np.exp(-(t - self.t) / 0.045)))
            self.xy = self.xy + move + blend
            self.pending = self.pending - blend
            self.sigma = self.sigma + np.where(good, 0.0008, np.where(self.seen, 0.004, 0.03)) * size
            # history holds the pure track, so later corrections are measured against it
            for h in self.history.values():
                h += blend
            self.history[frame_id] = self.xy.copy()
            while len(self.history) > self.HISTORY:
                self.history.pop(next(iter(self.history)))
        self.previous, self.t, self.mesh = gray, t, mesh
        self.latest = frame_id

    def follow(self, xy: np.ndarray, sigma: np.ndarray) -> None:
        """Go where the pinned head model sees the landmarks in this picture (see carry.py).

        In quiet moments the two agree to about half a percent and optical flow is the steadier one; in quick movement it
        slips, and this takes over.
        """
        if self.xy is None:
            self.sigma, self.pending, self.seen = sigma.copy(), np.zeros_like(xy), True
            self.xy, self.gap = xy.copy(), None
        else:
            off = xy - self.xy
            if self.gap is not None:                        # at rest only what lasts counts: a slip does, grain does not
                off = self.gap + (off - self.gap) * max(self.quick, 1 - float(np.exp(-self.dt / 0.3)))
            far = np.linalg.norm(off, axis=1) / (SLIP * max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])))
            x = np.maximum(np.minimum(far, 3), np.median(far)) ** 4
            share = (x / (1 + x))[:, None].astype(np.float32)
            self.xy = self.xy + off * share
            self.gap = off * (1 - share)
            self.pending = self.pending * (1 - share)
            self.sigma = self.sigma + (np.minimum(self.sigma, sigma) - self.sigma) * share[:, 0]
        self.history[self.latest] = self.xy.copy()

    def guide(self, projected: np.ndarray, facing: np.ndarray, measured: np.ndarray) -> None:
        """Let the fitted head place what optical flow cannot see.

        Points on the far side have no image motion of their own; following their neighbours would
        drag the fit during a turn. The visible ones are only pulled gently, which stops slow drift.
        """
        self.seen = facing > 0.15
        pull = np.where(self.seen, 0.1, 1.0) * measured
        if self.mesh is not None:
            pull[self.fast & self.seen] = 0
        self.xy = (self.xy + (projected - self.xy) * pull[:, None]).astype(np.float32)
        self.history[self.latest] = self.xy.copy()

    def correct(self, frame_id: int, points: Points, bond=None) -> None:
        if self.xy is None or not self.history:
            self.seed(frame_id, points)
            return
        # The network usually starts on a picture taken just before its last answer was applied, so right
        # after a seed that picture predates the track. The oldest known position is then the closest one;
        # seeding again would leave the track one network delay behind for ever.
        then = self.history[frame_id if frame_id in self.history else min(self.history)]
        self.bond = bond
        off = points.xy - then
        size = max(np.ptp(points.xy[:, 0]), np.ptp(points.xy[:, 1]))
        # Two answers about the very same face differ by about 1 % of its size. Such small differences are averaged
        # over several answers; following each one would make a motionless head tremble four times a second.
        x = np.maximum(np.linalg.norm(off, axis=1), np.median(np.linalg.norm(off, axis=1))) / (STEADY * size)
        share = np.maximum(x * x / (1 + x * x), 0.15)
        share[self.fast] = 1                                # a glance moves the iris by no more than that; `Eyes` steadies it
        self.pending = off * share[:, None].astype(np.float32)
        self.sigma = points.sigma.copy()
